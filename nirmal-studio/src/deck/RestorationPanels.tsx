/** Quick presets, coverage mode, splice/verification controls, and the fine-tuning knobs for restoration and upscale. */
import type { CSSProperties } from 'react'
import {
  matchQuickPreset,
  QUICK_PRESETS,
  queueActions,
  useQueueStore,
} from '../stores/queueStore.ts'
import { stageActions, useStageStore } from '../stores/stageStore.ts'
// Clears through the paint module so coverage returns to its previous mode once no strokes remain.
import { clearStrokes } from '../stage/paintStrokes.ts'
import type { BlurBackend, QualityPreset, RestorationSettingsSubset } from '../lib/upscaleApiV2.ts'
import type { StudioGuideKey } from '../lib/studioGuidance.ts'
import { InfoTip, Note, Section, Segmented, SliderField, Toggle, type SegmentOption } from './controls.tsx'

/** Tile overlap paired with each tile size; Core needs both or neither. */
export const UPSCALE_TILE_OVERLAP = 32

/** A preset button with its (i) beside it. The button keeps the preset's flex share, so the bar still wraps the same way. */
const PRESET_CELL: CSSProperties = { display: 'flex', alignItems: 'stretch', gap: 2, flex: '1 1 92px', minWidth: 0 }

export function PresetBar() {
  const active = useQueueStore(matchQuickPreset)
  return (
    <div className="op-preset-bar" role="group" aria-label="Quick presets">
      {QUICK_PRESETS.map((preset) => (
        // The (i) sits beside the button, not inside it: a button cannot contain another interactive control.
        <div key={preset.id} style={PRESET_CELL}>
          <button
            type="button"
            className="op-preset"
            data-preset={preset.id}
            aria-pressed={active === preset.id}
            onClick={() => queueActions.applyQuickPreset(preset.id)}
          >
            <strong>{preset.label}</strong>
            <small>{preset.detail}</small>
          </button>
          <InfoTip info={`preset.${preset.id}` as StudioGuideKey} />
        </div>
      ))}
      <div className="op-info-row"><InfoTip info="deck.presets" /></div>
    </div>
  )
}

export function CoverageSection() {
  const coverageMode = useQueueStore((s) => s.coverageMode)
  const sensitivity = useQueueStore((s) => s.sensitivity)
  const propagateMode = useStageStore((s) => s.propagateMode)
  const strokeCount = useStageStore((s) => s.manualStrokes.length)

  return (
    <Section id="coverage" title="Coverage Mode" info="coverage.mode">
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
            label="Detection sensitivity" info="coverage.sensitivity"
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
            label="Span propagation" info="coverage.propagation"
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
          <button type="button" className="op-button" disabled={strokeCount === 0} onClick={clearStrokes}>
            Clear strokes
          </button>
        </>
      )}
      {coverageMode === 'full_frame' && <Note>Every frame is restored in full; detection and ROI cropping are skipped.</Note>}
    </Section>
  )
}

const RESCUE_MODES: readonly SegmentOption<RestorationSettingsSubset['rescue_mode']>[] = [
  { value: 'auto_guided', label: 'Auto guided' },
  { value: 'direct_diffusion', label: 'Direct diffusion' },
  { value: 'two_stage', label: 'Two stage' },
]

const WINDOW_FRAME_OPTIONS: readonly SegmentOption<string>[] = [
  { value: 'default', label: 'Default' },
  { value: '9', label: '9' },
  { value: '13', label: '13' },
  { value: '17', label: '17' },
]

const BLUR_BACKEND_OPTIONS: readonly SegmentOption<BlurBackend>[] = [
  { value: 'auto', label: 'Auto' },
  { value: 'restormer_defocus', label: 'Defocus' },
  { value: 'restormer_motion', label: 'Motion' },
]

/** De-Mosaic and Deblur fine tuning: LTX strength and window, rescue mode, and the deblur backend. */
export function RestorationTuningSection() {
  const restoration = useQueueStore((s) => s.restoration)
  const deblur = useQueueStore((s) => s.workflowMode === 'deblur')

  return (
    <Section id="tuning" title="Fine tuning" defaultOpen={false} info="tune.section">
      <SliderField
        label="LTX strength"
        info="tune.ltxStrength"
        min={0.5}
        max={1.4}
        step={0.05}
        value={restoration.ltx_strength ?? 1}
        onChange={(ltx_strength) => queueActions.updateRestoration({ ltx_strength })}
      />
      <Segmented
        label="LTX window frames" info="tune.ltxWindow"
        value={restoration.ltx_window_frames == null ? 'default' : String(restoration.ltx_window_frames)}
        options={WINDOW_FRAME_OPTIONS}
        onChange={(value) => queueActions.updateRestoration({ ltx_window_frames: value === 'default' ? null : Number(value) })}
      />
      <Segmented
        label="Rescue mode" info="tune.rescue"
        value={restoration.rescue_mode}
        options={RESCUE_MODES}
        onChange={(rescue_mode) => queueActions.updateRestoration({ rescue_mode })}
      />
      {deblur && (
        <Segmented
          label="Blur backend" info="tune.blurBackend"
          value={restoration.blur_backend ?? 'auto'}
          options={BLUR_BACKEND_OPTIONS}
          onChange={(blur_backend) => queueActions.updateRestoration({ blur_backend })}
        />
      )}
    </Section>
  )
}

const SCALE_OPTIONS: readonly SegmentOption<string>[] = [
  { value: '1.5', label: '1.5×' },
  { value: '2', label: '2×' },
  { value: '4', label: '4×' },
]

const QUALITY_OPTIONS: readonly SegmentOption<QualityPreset>[] = [
  { value: 'fast', label: 'Fast' },
  { value: 'balanced', label: 'Balanced' },
  // The wire value is `detail`; the deck calls it Quality.
  { value: 'detail', label: 'Quality' },
]

const TILE_OPTIONS: readonly SegmentOption<string>[] = [
  { value: 'auto', label: 'Auto' },
  { value: '256', label: '256' },
  { value: '512', label: '512' },
  { value: '768', label: '768' },
]

/** Upscale factor, quality and tiling. Shown in Upscale mode and when upscaling is chained after restoration. */
export function UpscaleTuningSection() {
  const upscale = useQueueStore((s) => s.upscale)
  const scaleValue = upscale.scale.kind === 'factor' ? String(upscale.scale.value) : 'target'

  return (
    <Section id="upscale-tuning" title="Upscale settings" info="upscale.section">
      <Segmented
        label="Upscale factor" info="upscale.factor"
        value={scaleValue}
        options={SCALE_OPTIONS}
        onChange={(value) => queueActions.updateUpscale({ scale: { kind: 'factor', value: Number(value) as 1.5 | 2 | 4 } })}
      />
      <Segmented
        label="Quality preset" info="upscale.quality"
        value={upscale.quality_preset}
        options={QUALITY_OPTIONS}
        onChange={(quality_preset) => queueActions.updateUpscale({ quality_preset })}
      />
      <Segmented
        label="Tile size" info="upscale.tile"
        value={upscale.tile_size == null ? 'auto' : String(upscale.tile_size)}
        options={TILE_OPTIONS}
        onChange={(value) => {
          const tile = value === 'auto' ? null : Number(value)
          queueActions.updateUpscale({ tile_size: tile, tile_overlap: tile === null ? null : UPSCALE_TILE_OVERLAP })
        }}
      />
      <Note>Tiling trades speed for VRAM; models without tile support reject a fixed tile size.</Note>
    </Section>
  )
}

export function SpliceSection() {
  const spliceMode = useQueueStore((s) => s.spliceMode)
  const strict = useQueueStore((s) => s.strictAutoRevert)

  return (
    <Section id="splice" title="Splice Mode" info="splice.section">
      <Segmented
        label="Splice mode" info="splice.mode"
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
        info="splice.strictRevert"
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
