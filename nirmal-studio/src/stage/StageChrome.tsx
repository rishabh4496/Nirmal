/** Floating Instant Frame HUD and the viewer toolbar. */
import { useEffect, useRef, useSyncExternalStore } from 'react'
import type { CompareMode, CompareSlot } from '../lib/compareRuns.ts'
import { stageStore, useStageStore, useTelemetryStore } from '../stores/index.ts'
import type { InstantFrameHudPhase, ZoomPreset } from '../contracts/opticalStudioContract.ts'
import type { ViewportController } from './viewport.ts'
import { previewMetaStore } from './useInstantFrameBridge.ts'
import { stageNoticeStore } from './diagnostics.ts'

const PHASES: Array<[InstantFrameHudPhase, string]> = [
  ['source', 'Source'],
  ['tier1_fast', 'Tier 1 Fast'],
  ['tier2_temporal', 'Tier 2 Temporal'],
]
const RUNG_LABELS: Record<string, string> = {
  RUNG_1_TENSORRT_RTX: 'R1 TensorRT-RTX',
  RUNG_2_TORCH_COMPILE_OR_ORT_CUDA: 'R2 Compiled CUDA',
  RUNG_3_PYTORCH_CUDA_FP16: 'R3 PyTorch CUDA',
  RUNG_4_DIAGNOSTIC_CPU: 'R4 Diagnostic CPU',
}
const ZOOMS: Array<[ZoomPreset, string]> = [['fit', 'Fit'], [1, '100%'], [2, '200%'], [4, '400%']]

export function InstantFrameHud({ onPin }: { onPin: (slot: CompareSlot) => void }) {
  const phase = useStageStore((s) => s.instantPhase)
  const elapsed = useStageStore((s) => s.livePreviewElapsedMs)
  // A preview of another frame is hidden by the stage, so it cannot be pinned either.
  const ready = useStageStore((s) => s.livePreviewUrl !== null && s.instantPhase !== 'source')
  const tier = useStageStore((s) => s.livePreviewTier)
  const inferring = useTelemetryStore((s) => s.isInferring)
  const meta = useSyncExternalStore(previewMetaStore.subscribe, previewMetaStore.getState)
  const error = useSyncExternalStore(stageNoticeStore.subscribe, () => stageNoticeStore.getState().previewError)
  const hint = useSyncExternalStore(stageNoticeStore.subscribe, () => stageNoticeStore.getState().previewHint ?? null)
  const cpu = meta.gpuRung === 'RUNG_4_DIAGNOSTIC_CPU'
  // After a failed Tier 2 pass the Tier 1 result is still what is on screen.
  const shown = phase === 'error' && ready ? (tier === 2 ? 'tier2_temporal' : 'tier1_fast') : phase

  return (
    <div className="op-hud op-float op-glass" data-op-chrome aria-label="Instant Frame" role="group">
      {PHASES.map(([id, label]) => (
        <span key={id} className="op-step" data-status={shown === id ? 'active' : undefined}>{label}</span>
      ))}
      {/* Only the status and hint are announced; the frame counter and timings tick on every frame. */}
      <span role="status" style={{ display: 'contents' }}>
        {inferring && <span className="op-muted">Rendering…</span>}
        {hint && !inferring && <span className="op-muted" role="note">{hint}</span>}
      </span>
      {ready && meta.httpFallback && <span className="op-warn">HTTP fallback: coverage mode and brush mask not applied</span>}
      {meta.excluded && <span className="op-warn">Span excluded</span>}
      {ready && meta.gpuRung && <span className={cpu ? 'op-warn' : 'op-muted'}>{RUNG_LABELS[meta.gpuRung]}</span>}
      {ready && elapsed != null && <span>{Math.round(elapsed)} ms</span>}
      {ready && meta.temporalWindow > 1 && <span className="op-muted">{meta.temporalWindow}-frame window</span>}
      {ready && <span className="op-muted">f {meta.frameIndex}</span>}
      <button type="button" className="op-btn" disabled={!ready} onClick={() => onPin('A')}>Pin Snapshot A</button>
      <button type="button" className="op-btn" disabled={!ready} onClick={() => onPin('B')}>Pin Snapshot B</button>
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
      <span className="op-sep" />
      <button type="button" className="op-btn" aria-pressed={compare} onClick={() => stageStore.setState({ compareEnabled: !compare })}>
        Compare
      </button>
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
      {loupe && [2, 4].map((value) => (
        <button key={value} type="button" className="op-btn" aria-pressed={loupeZoom === value} onClick={() => stageStore.setState({ loupeZoom: value })}>
          {value}x
        </button>
      ))}
      <span className="op-sep" />
      <button type="button" className="op-btn" aria-pressed={painting} onClick={() => stageStore.setState({ paintActive: !painting })}>
        Brush
      </button>
      <button
        type="button"
        className="op-btn"
        aria-pressed={cropping}
        onClick={() => stageStore.setState({ cropBox: cropping ? null : [0.2, 0.2, 0.8, 0.8] })}
      >
        Region
      </button>
    </div>
  )
}
