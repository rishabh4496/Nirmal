/** Quick presets, coverage mode, and splice/verification controls. */
import {
  matchQuickPreset,
  QUICK_PRESETS,
  queueActions,
  useQueueStore,
} from '../stores/queueStore.ts'
import { stageActions, useStageStore } from '../stores/stageStore.ts'
import { Note, Section, Segmented, Toggle } from './controls.tsx'

export function PresetBar() {
  const active = useQueueStore(matchQuickPreset)
  return (
    <div className="op-preset-bar" role="group" aria-label="Quick presets">
      {QUICK_PRESETS.map((preset) => (
        <button
          key={preset.id}
          type="button"
          className="op-preset"
          data-preset={preset.id}
          aria-pressed={active === preset.id}
          onClick={() => queueActions.applyQuickPreset(preset.id)}
        >
          <strong>{preset.label}</strong>
          <small>{preset.detail}</small>
        </button>
      ))}
    </div>
  )
}

export function CoverageSection() {
  const coverageMode = useQueueStore((s) => s.coverageMode)
  const sensitivity = useQueueStore((s) => s.sensitivity)
  const propagateMode = useStageStore((s) => s.propagateMode)
  const strokeCount = useStageStore((s) => s.manualStrokes.length)

  return (
    <Section id="coverage" title="Coverage Mode">
      <Segmented
        label="Coverage mode"
        value={coverageMode}
        options={[
          { value: 'auto_spans', label: 'Auto Spans' },
          { value: 'manual_brush', label: 'Manual Brush' },
          { value: 'full_frame', label: 'Full Frame' },
        ]}
        onChange={(mode) => {
          queueActions.setCoverageMode(mode)
          stageActions.setPaintActive(mode === 'manual_brush')
        }}
      />
      {coverageMode === 'auto_spans' && (
        <>
          <Segmented
            label="Detection sensitivity"
            value={sensitivity}
            options={[
              { value: 'low', label: 'Low' },
              { value: 'balanced', label: 'Balanced' },
              { value: 'aggressive', label: 'Aggressive' },
            ]}
            onChange={queueActions.setSensitivity}
          />
          <Note>The GPU detector finds affected spans; toggle individual spans on the timeline to preview them.</Note>
        </>
      )}
      {coverageMode === 'manual_brush' && (
        <>
          <Segmented
            label="Span propagation"
            value={propagateMode}
            options={[
              { value: 'none', label: 'This frame' },
              { value: 'bbox_track', label: 'Box tracking' },
              { value: 'optical_flow', label: 'Optical flow', disabled: true, hint: 'Not available in this worker build' },
            ]}
            onChange={stageActions.setPropagateMode}
          />
          <Note>
            <span className="op-tabular">{strokeCount}</span> brush stroke{strokeCount === 1 ? '' : 's'}.
            Box tracking covers the selected span, or the trimmed range.
          </Note>
          <button type="button" className="op-button" disabled={strokeCount === 0} onClick={stageActions.clearStrokes}>
            Clear strokes
          </button>
        </>
      )}
      {coverageMode === 'full_frame' && <Note>Every frame is restored in full; detection and ROI cropping are skipped.</Note>}
    </Section>
  )
}

export function SpliceSection() {
  const spliceMode = useQueueStore((s) => s.spliceMode)
  const strict = useQueueStore((s) => s.strictAutoRevert)

  return (
    <Section id="splice" title="Splice Mode">
      <Segmented
        label="Splice mode"
        value={spliceMode}
        options={[
          { value: 'smart_gop', label: 'Smart GOP Splice' },
          { value: 'full_reencode', label: 'Full Re-encode' },
          { value: 'auto', label: 'Auto' },
        ]}
        onChange={queueActions.setSpliceMode}
      />
      <Toggle
        label="Strict auto-revert (replace failing spans with source frames)"
        checked={strict}
        onChange={queueActions.setStrictAutoRevert}
      />
      <Note tone={strict ? 'warning' : 'info'}>
        {strict
          ? 'Spans that fail verification are reverted to the original footage.'
          : 'Telemetry only: restored frames are always kept and quality scores are flagged for review.'}
      </Note>
    </Section>
  )
}
