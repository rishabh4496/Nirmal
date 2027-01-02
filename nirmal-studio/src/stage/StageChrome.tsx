/** Floating Instant Frame HUD and the viewer toolbar. */
import { useEffect, useRef, useSyncExternalStore } from 'react'
import type { CompareMode, CompareSlot } from '../lib/compareRuns.ts'
import { engineChipLabel, type StudioGuideKey } from '../lib/studioGuidance.ts'
import { stageStore, useStageStore, useTelemetryStore, useQueueStore } from '../stores/index.ts'
import type { InstantFrameHudPhase, ZoomPreset } from '../contracts/opticalStudioContract.ts'
import { InfoTip } from '../components/InfoTip.tsx'
import type { ViewportController } from './viewport.ts'
import { previewMetaStore, selectPreviewView, type PreviewView } from './useInstantFrameBridge.ts'
import { stageNoticeStore } from './diagnostics.ts'

type TierView = Exclude<PreviewView, 'auto'>

/** The three views, in the order the HUD shows them. `phase` is the status the HUD shows for that view. */
const TIER_STEPS: ReadonlyArray<{ view: TierView; label: string; phase: InstantFrameHudPhase; info: StudioGuideKey; hint: string }> = [
  { view: 'source', label: 'Source', phase: 'source', info: 'stage.source', hint: 'Show the untouched source frame' },
  { view: 'tier1', label: 'Tier 1 Fast', phase: 'tier1_fast', info: 'stage.tier1', hint: 'Fast single-frame restoration' },
  { view: 'tier2', label: 'Tier 2 Temporal', phase: 'tier2_temporal', info: 'stage.tier2', hint: 'Temporal restoration across neighbouring frames' },
]
const RUNG_LABELS: Record<string, string> = {
  RUNG_1_TENSORRT_RTX: 'R1 TensorRT-RTX',
  RUNG_2_TORCH_COMPILE_OR_ORT_CUDA: 'R2 Compiled CUDA',
  RUNG_3_PYTORCH_CUDA_FP16: 'R3 PyTorch CUDA',
  RUNG_4_DIAGNOSTIC_CPU: 'R4 Diagnostic CPU',
}
const ZOOMS: Array<[ZoomPreset, string]> = [['fit', 'Fit'], [1, '100%'], [2, '200%'], [4, '400%']]
const REGION_HINT = '0 regions detected — switch Coverage to Full Frame or paint with Brush'

export function InstantFrameHud({ onPin }: { onPin: (slot: CompareSlot) => void }) {
  const phase = useStageStore((s) => s.instantPhase)
  const elapsed = useStageStore((s) => s.livePreviewElapsedMs)
  // A preview of another frame is hidden by the stage, so it cannot be pinned either.
  const tier = useStageStore((s) => s.livePreviewTier)
  const inferring = useTelemetryStore((s) => s.isInferring)
  const coverage = useQueueStore((s) => s.coverageMode)
  const meta = useSyncExternalStore(previewMetaStore.subscribe, previewMetaStore.getState)
  const error = useSyncExternalStore(stageNoticeStore.subscribe, () => stageNoticeStore.getState().previewError)
  const hint = useSyncExternalStore(stageNoticeStore.subscribe, () => stageNoticeStore.getState().previewHint ?? null)
  const view = meta.selectedView
  const ready = useStageStore((s) => s.livePreviewUrl !== null && s.instantPhase !== 'source')
  // Snapshot B pairs with Snapshot A, so it waits until A exists; pinning B first would silently create A.
  const hasSnapshotA = useStageStore((s) => s.pinnedSnapshotA !== null)
  const cpu = meta.gpuRung === 'RUNG_4_DIAGNOSTIC_CPU'
  // After a failed Tier 2 pass the Tier 1 result is still what is on screen.
  const shown = phase === 'error' && ready ? (tier === 2 ? 'tier2_temporal' : 'tier1_fast') : phase
  // Pins the result on screen: nothing to pin while Source is chosen, or while the chosen tier has no result yet.
  const pinnable = ready && view !== 'source' && (view === 'tier1'
    ? meta.tier1Url !== null
    : view === 'tier2' ? meta.tier2Url !== null : (meta.tier2Url ?? meta.tier1Url) !== null)

  return (
    <div className="op-hud op-float op-glass" data-op-chrome aria-label="Instant Frame" role="group">
      {TIER_STEPS.map((step) => {
        const selected = view === 'auto' ? shown === step.phase : view === step.view
        return (
          <span key={step.view} className="op-step-group">
            <button
              type="button"
              className="op-step op-step-btn"
              aria-pressed={selected}
              data-status={selected ? 'active' : undefined}
              title={step.hint}
              onClick={() => selectPreviewView(step.view)}
            >
              {step.label}
            </button>
            <InfoTip info={step.info} />
          </span>
        )
      })}
      {/* Only the status and hint are announced; the frame counter and timings tick on every frame. */}
      <span role="status" style={{ display: 'contents' }}>
        {inferring && <span className="op-muted">Rendering…</span>}
        {hint && !inferring && <span className="op-muted" role="note">{hint}</span>}
      </span>
      {ready && meta.httpFallback && <span className="op-warn">HTTP fallback: coverage mode and brush mask not applied</span>}
      {meta.excluded && <span className="op-warn">Span excluded</span>}
      {ready && meta.engineUsed && (
        <span className="op-chip op-hud-chip" data-engine={meta.engineUsed}>{engineChipLabel(meta.engineUsed)}</span>
      )}
      {ready && meta.fallbackUsed && <span className="op-hud-amber">Fallback engine</span>}
      {ready && meta.previewNote && <span className="op-muted">{meta.previewNote}</span>}
      {ready && coverage === 'auto_spans' && meta.detectedRegions === 0 && (
        <span className="op-hud-amber" data-testid="region-hint">{REGION_HINT}</span>
      )}
      {ready && meta.tier2Failed && <span className="op-hud-amber">Tier 2 failed — showing Tier 1</span>}
      {ready && meta.gpuRung && (
        <span className={cpu ? 'op-warn op-step-group' : 'op-muted op-step-group'}>
          {RUNG_LABELS[meta.gpuRung]}
          <InfoTip info="stage.gpuRung" />
        </span>
      )}
      {ready && elapsed != null && <span>{Math.round(elapsed)} ms</span>}
      {ready && meta.temporalWindow > 1 && <span className="op-muted">{meta.temporalWindow}-frame window</span>}
      {ready && <span className="op-muted">f {meta.frameIndex}</span>}
      <button type="button" className="op-btn" disabled={!pinnable} onClick={() => onPin('A')}>Pin Snapshot A</button>
      <button type="button" className="op-btn" disabled={!pinnable || !hasSnapshotA} title={hasSnapshotA ? undefined : 'Pin Snapshot A first'} onClick={() => onPin('B')}>Pin Snapshot B</button>
      <InfoTip info="stage.pin" />
      {phase === 'error' && error && (
        <span className="op-error" role="alert" style={{ flexBasis: '100%' }}>{error.message}</span>
      )}
    </div>
  )
}

export function StageToolbar({ viewport }: { viewport: ViewportController }) {
  const preset = useStageStore((s) => s.zoomPreset)
  const zoom = useStageStore((s) => s.zoom)
  const compare = useStageStore((s) => s.compareEnabled)
  const mode = useStageStore((s) => s.compareMode)
  const hasA = useStageStore((s) => s.pinnedSnapshotA !== null)
  const hasB = useStageStore((s) => s.pinnedSnapshotB !== null)
  const loupe = useStageStore((s) => s.loupeEnabled)
  const loupeZoom = useStageStore((s) => s.loupeZoom)
  const painting = useStageStore((s) => s.paintActive)
  const cropping = useStageStore((s) => s.cropBox !== null)
  const readout = useRef<HTMLSpanElement>(null)

  useEffect(() => viewport.subscribe((view) => {
    if (readout.current) readout.current.textContent = `${Math.round(view.zoom * 100)}%`
  }), [viewport])

  return (
    <div className="op-toolbar op-float op-glass" data-op-chrome role="toolbar" aria-label="Viewer">
      {ZOOMS.map(([value, label]) => (
        <button
          key={label}
          type="button"
          className="op-btn"
          aria-pressed={value === 'fit' ? preset === 'fit' : preset !== 'fit' && Math.abs(zoom - value) < 0.001}
          onClick={() => viewport.applyPreset(value)}
        >
          {label}
        </button>
      ))}
      <span ref={readout} className="op-muted" style={{ minWidth: '6ch', textAlign: 'right' }} />
      <InfoTip info="stage.zoom" />
      <span className="op-sep" />
      <button type="button" className="op-btn" aria-pressed={compare} onClick={() => stageStore.setState({ compareEnabled: !compare })}>
        Compare
      </button>
      <InfoTip info="stage.compare" />
      {compare && (
        <select
          className="op-field"
          aria-label="Comparison pair"
          value={mode}
          onChange={(event) => stageStore.setState({ compareMode: event.target.value as CompareMode })}
        >
          <option value="source_vs_live">Source vs Live</option>
          <option value="snapshot_vs_live" disabled={!hasA}>Snapshot A vs Live</option>
          <option value="snapshot_a_vs_b" disabled={!hasA || !hasB}>Snapshot A vs B</option>
        </select>
      )}
      <button type="button" className="op-btn" aria-pressed={loupe} onClick={() => stageStore.setState({ loupeEnabled: !loupe })}>
        Loupe
      </button>
      <InfoTip info="stage.loupe" />
      {loupe && [2, 4].map((value) => (
        <button key={value} type="button" className="op-btn" aria-pressed={loupeZoom === value} onClick={() => stageStore.setState({ loupeZoom: value })}>
          {value}x
        </button>
      ))}
      <span className="op-sep" />
      <button type="button" className="op-btn" aria-pressed={painting} onClick={() => stageStore.setState({ paintActive: !painting })}>
        Brush
      </button>
      <InfoTip info="stage.brush" />
      <button
        type="button"
        className="op-btn"
        aria-pressed={cropping}
        onClick={() => stageStore.setState({ cropBox: cropping ? null : [0.2, 0.2, 0.8, 0.8] })}
      >
        Region
      </button>
      <InfoTip info="stage.region" />
    </div>
  )
}
