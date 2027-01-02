/** Floating brush controls: tool, radius, temporal propagation, undo and clear. */
import { stageStore, useStageStore } from '../stores'
import type { StageViewportState } from '../contracts/opticalStudioContract'
import { clearStrokes, undoStroke } from '../stage/paintStrokes'
import { ensureStageStyles } from '../stage/baseStyles'

const MIN_RADIUS = 8
const MAX_RADIUS = 120

// Optical flow has no worker build, and deck preflight blocks it, so the bar must not offer it either.
const PROPAGATE_OPTIONS: Array<[StageViewportState['propagateMode'], string, boolean]> = [
  ['none', 'This frame only', false],
  ['bbox_track', 'Track box', false],
  ['optical_flow', 'Optical flow (unavailable)', true],
]

export function PaintBar() {
  ensureStageStyles()
  const active = useStageStore((s) => s.paintActive)
  const radius = useStageStore((s) => s.brushRadiusPx)
  const erase = useStageStore((s) => s.brushErase)
  const propagate = useStageStore((s) => s.propagateMode)
  const strokeCount = useStageStore((s) => s.manualStrokes.length)
  const isImage = useStageStore((s) => s.activeMedia?.mediaKind === 'image')

  if (!active) return null
  return (
    <div className="op-paint-bar op-float op-glass" data-op-chrome data-testid="paint-bar" role="toolbar" aria-label="Mask brush">
      <button type="button" className="op-btn" aria-pressed={!erase} onClick={() => stageStore.setState({ brushErase: false })}>
        Brush
      </button>
      <button type="button" className="op-btn" aria-pressed={erase} onClick={() => stageStore.setState({ brushErase: true })}>
        Eraser
      </button>
      <span className="op-sep" />
      <label className="op-row">
        Radius
        <input
          type="range"
          min={MIN_RADIUS}
          max={MAX_RADIUS}
          value={radius}
          onChange={(event) => stageStore.setState({ brushRadiusPx: Number(event.target.value) })}
        />
        <span style={{ minWidth: '5ch' }}>{radius}px</span>
      </label>
      {!isImage && (
        <>
          <span className="op-sep" />
          <select
            className="op-field"
            aria-label="Temporal propagation"
            value={propagate}
            onChange={(event) =>
              stageStore.setState({ propagateMode: event.target.value as StageViewportState['propagateMode'] })}
          >
            {PROPAGATE_OPTIONS.map(([value, label, disabled]) => (
              <option key={value} value={value} disabled={disabled}>{label}</option>
            ))}
          </select>
        </>
      )}
      <span className="op-sep" />
      <button type="button" className="op-btn" disabled={strokeCount === 0} onClick={undoStroke}>Undo</button>
      <button type="button" className="op-btn" disabled={strokeCount === 0} onClick={clearStrokes}>Clear masks</button>
    </div>
  )
}

export default PaintBar
