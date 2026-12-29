import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type MouseEvent,
} from 'react'
import { FxSurface3D, useStudioVisualFx } from './FxSurface3D'

export type HeatmapSpanKind =
  | 'clean_passthrough'
  | 'mosaic_ltx'
  | 'prior_demosaic_rescue'
  | 'verified'
  | 'flagged_retry'

export type PreviewViewMode = 'split' | 'side-by-side' | 'before' | 'after'

export const PREVIEW_VIEW_MODES: ReadonlyArray<{ id: PreviewViewMode; label: string }> = [
  { id: 'split', label: 'Split Wipe' },
  { id: 'side-by-side', label: 'Side-by-Side' },
  { id: 'before', label: 'Original Only' },
  { id: 'after', label: 'Restored Only' },
]

export interface TimelineSpanSegment {
  id: string
  startFrame: number
  endFrame: number
  kind: HeatmapSpanKind
  label: string
  shotId: number
  confidence: number | null
  enabled: boolean
}

export interface ManualRoiRect {
  id: string
  x: number
  y: number
  w: number
  h: number
}

const TOTAL_PREVIEW_FRAMES = 960
const PREVIEW_FPS = 24

const INITIAL_SPANS: TimelineSpanSegment[] = [
  { id: 'sp-1', startFrame: 0, endFrame: 120, kind: 'mosaic_ltx', label: 'Mosaic LTX-2.5 Span 1', shotId: 1, confidence: 0.96, enabled: true },
  { id: 'sp-2', startFrame: 121, endFrame: 440, kind: 'clean_passthrough', label: 'Clean Lossless Passthrough', shotId: 2, confidence: null, enabled: true },
  { id: 'sp-3', startFrame: 441, endFrame: 615, kind: 'prior_demosaic_rescue', label: 'Prior-Demosaic Rescue Span 2', shotId: 3, confidence: 0.89, enabled: true },
  { id: 'sp-4', startFrame: 616, endFrame: 785, kind: 'clean_passthrough', label: 'Clean Lossless Passthrough', shotId: 4, confidence: null, enabled: true },
  { id: 'sp-5', startFrame: 786, endFrame: 905, kind: 'verified', label: 'Verified Restored Span 3', shotId: 5, confidence: 0.94, enabled: true },
  { id: 'sp-6', startFrame: 906, endFrame: 959, kind: 'flagged_retry', label: 'Borderline Retry Review', shotId: 5, confidence: 0.62, enabled: true },
]

const M3_TIMELINE_CSS = `
.m3-timeline-scope {
  --m3-tl-surface: rgba(18, 27, 46, 0.82);
  --m3-tl-surface-high: rgba(26, 38, 64, 0.92);
  --m3-tl-ink: #eef4ff;
  --m3-tl-ink-soft: #a8b8d4;
  --m3-tl-outline: rgba(148, 185, 255, 0.24);
  --m3-tl-primary: #38d9ff;
  --m3-tl-on-primary: #04212b;
  --m3-tl-primary-container: rgba(34, 211, 238, 0.18);
  --m3-tl-on-primary-container: #b7f5ff;
  --m3-tl-input-bg: rgba(7, 12, 24, 0.78);
  --m3-tl-track-bg: rgba(5, 8, 17, 0.85);
}

html[data-nirmal-theme="paper"] .m3-timeline-scope {
  --m3-tl-surface: #ffffff;
  --m3-tl-surface-high: #edf2f8;
  --m3-tl-ink: #0f172a;
  --m3-tl-ink-soft: #3b4b63;
  --m3-tl-outline: rgba(15, 23, 42, 0.16);
  --m3-tl-primary: #087f9b;
  --m3-tl-on-primary: #ffffff;
  --m3-tl-primary-container: #d8f3fa;
  --m3-tl-on-primary-container: #064152;
  --m3-tl-input-bg: #f8fafc;
  --m3-tl-track-bg: #e2e8f0;
}

.m3-timeline-scope .nle-card-header h3,
.m3-timeline-scope .nle-heatmap-title,
.m3-timeline-scope .nle-span-inspector-meta strong {
  color: var(--m3-tl-ink);
}

.m3-timeline-scope .nle-heatmap-legend,
.m3-timeline-scope .nle-span-inspector-meta span,
.m3-timeline-scope .nle-slider-inline,
.m3-timeline-scope .nle-time-field {
  color: var(--m3-tl-ink-soft);
}

.m3-timeline-scope .nle-span-inspector {
  background: var(--m3-tl-surface-high);
  border-color: var(--m3-tl-outline);
}

.m3-timeline-scope .nle-heatmap-track {
  background: var(--m3-tl-track-bg);
  border-color: var(--m3-tl-outline);
}

.m3-timeline-scope .nle-time-field input {
  background: var(--m3-tl-input-bg);
  border-color: var(--m3-tl-outline);
  color: var(--m3-tl-ink);
  border-radius: 12px;
}

.m3-timeline-scope .nle-chip-btn {
  background: var(--m3-tl-surface-high);
  border-color: var(--m3-tl-outline);
  color: var(--m3-tl-ink);
  border-radius: 999px;
}

.m3-timeline-scope .nle-chip-btn-primary,
.m3-timeline-scope .nle-chip-btn-active {
  background: var(--m3-tl-primary);
  border-color: var(--m3-tl-primary);
  color: var(--m3-tl-on-primary);
}

html[data-nirmal-theme="paper"] .m3-timeline-scope .nle-metric-pill {
  background: #edf2f8;
  color: #0f172a;
}

html[data-nirmal-theme="paper"] .m3-timeline-scope .nle-metric-emerald {
  border-color: rgba(4, 120, 87, 0.45);
  color: #065f46;
}

html[data-nirmal-theme="paper"] .m3-timeline-scope .nle-metric-cyan {
  border-color: rgba(8, 127, 155, 0.45);
  color: #064152;
}

.m3-viewmode-bar {
  display: inline-flex;
  flex-wrap: wrap;
  gap: 6px;
  padding: 4px;
  border-radius: 999px;
  background: var(--m3-tl-surface-high);
  border: 1px solid var(--m3-tl-outline);
  margin-bottom: 12px;
}

.m3-viewmode-btn {
  padding: 6px 13px;
  border-radius: 999px;
  border: 1px solid transparent;
  background: transparent;
  color: var(--m3-tl-ink-soft);
  font-size: 0.78rem;
  font-weight: 700;
  cursor: pointer;
  transition: transform 180ms ease, background 180ms ease, color 180ms ease;
}

.m3-viewmode-btn:hover {
  color: var(--m3-tl-ink);
}

.m3-viewmode-btn-active {
  background: var(--m3-tl-primary);
  color: var(--m3-tl-on-primary);
}

.m3-sbs-grid {
  position: relative;
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 2px;
  width: 100%;
  height: 100%;
  background: var(--m3-tl-outline);
}

@media (max-width: 640px) {
  .m3-sbs-grid {
    grid-template-columns: 1fr;
  }
}

.m3-sbs-pane {
  position: relative;
  overflow: hidden;
  width: 100%;
  height: 100%;
}

@media (prefers-reduced-motion: reduce) {
  .m3-timeline-scope * {
    transition: none !important;
  }
}
`

export function formatSecondsToTimecode(totalSeconds: number): string {
  const clamped = Math.max(0, Math.round(totalSeconds))
  const hours = Math.floor(clamped / 3600)
  const minutes = Math.floor((clamped % 3600) / 60)
  const seconds = clamped % 60
  return `${String(hours).padStart(2, '0')}:${String(minutes).padStart(2, '0')}:${String(seconds).padStart(2, '0')}`
}

export function parseTimecodeToSeconds(input: string): number | null {
  const trimmed = input.trim()
  if (!trimmed) return null
  const parts = trimmed.split(':').map((p) => Number(p))
  if (parts.some((n) => !Number.isFinite(n) || n < 0)) return null
  if (parts.length === 1) return parts[0]!
  if (parts.length === 2) return parts[0]! * 60 + parts[1]!
  if (parts.length === 3) return parts[0]! * 3600 + parts[1]! * 60 + parts[2]!
  return null
}

export interface StudioTimelinePreviewProps {
  sourcePath?: string
  initialViewMode?: PreviewViewMode
  onJumpToScan?: () => void
  onQuickPreviewRange?: (startSec: number, durationSec: number) => void
}

export function StudioTimelinePreview({
  sourcePath,
  initialViewMode = 'split',
  onJumpToScan,
  onQuickPreviewRange,
}: StudioTimelinePreviewProps) {
  const { liteMode, gpuSaverActive } = useStudioVisualFx()
  const [viewMode, setViewMode] = useState<PreviewViewMode>(initialViewMode)
  const [splitPercent, setSplitPercent] = useState(50)
  const [zoom, setZoom] = useState(1)
  const [currentFrame, setCurrentFrame] = useState(64)
  const [playing, setPlaying] = useState(false)
  const [spans, setSpans] = useState<TimelineSpanSegment[]>(INITIAL_SPANS)
  const [hoveredSpanId, setHoveredSpanId] = useState<string | null>(null)

  // Dual-sync time picker (Start + End <-> Start + Duration)
  const [startSec, setStartSec] = useState(0)
  const [endSec, setEndSec] = useState(40)
  const [startInput, setStartInput] = useState('00:00:00')
  const [endInput, setEndInput] = useState('00:00:40')
  const [durationInput, setDurationInput] = useState('00:00:40')
  const [quickPreviewNote, setQuickPreviewNote] = useState<string | null>(null)

  // Manual ROI box painting
  const [roiBrushActive, setRoiBrushActive] = useState(false)
  const [manualRois, setManualRois] = useState<ManualRoiRect[]>([
    { id: 'roi-1', x: 38, y: 30, w: 24, h: 36 },
  ])
  const [draftRoi, setDraftRoi] = useState<{ x0: number; y0: number; x1: number; y1: number } | null>(null)
  const viewportRef = useRef<HTMLDivElement | null>(null)

  const visualPaused = liteMode || gpuSaverActive

  useEffect(() => {
    if (!playing || visualPaused) return
    const timer = window.setInterval(() => {
      setCurrentFrame((prev) => (prev + 1) % TOTAL_PREVIEW_FRAMES)
    }, Math.round(1000 / PREVIEW_FPS))
    return () => window.clearInterval(timer)
  }, [playing, visualPaused])

  const activeSpan = useMemo(
    () =>
      spans.find((s) => currentFrame >= s.startFrame && currentFrame <= s.endFrame) ?? spans[0]!,
    [spans, currentFrame],
  )

  const hoveredSpan = useMemo(
    () => spans.find((s) => s.id === hoveredSpanId) ?? null,
    [spans, hoveredSpanId],
  )

  const cleanRatioPercent = useMemo(() => {
    const cleanFrames = spans
      .filter((s) => s.kind === 'clean_passthrough' || !s.enabled)
      .reduce((acc, s) => acc + (s.endFrame - s.startFrame + 1), 0)
    return Math.round((cleanFrames / TOTAL_PREVIEW_FRAMES) * 100)
  }, [spans])

  const handleStartChange = useCallback(
    (value: string) => {
      setStartInput(value)
      const parsed = parseTimecodeToSeconds(value)
      if (parsed === null) return
      const nextEnd = Math.max(parsed + 1, endSec)
      setStartSec(parsed)
      setEndSec(nextEnd)
      setEndInput(formatSecondsToTimecode(nextEnd))
      setDurationInput(formatSecondsToTimecode(nextEnd - parsed))
    },
    [endSec],
  )

  const handleEndChange = useCallback(
    (value: string) => {
      setEndInput(value)
      const parsed = parseTimecodeToSeconds(value)
      if (parsed === null) return
      const clampedEnd = Math.max(startSec + 1, parsed)
      setEndSec(clampedEnd)
      setDurationInput(formatSecondsToTimecode(clampedEnd - startSec))
    },
    [startSec],
  )

  const handleDurationChange = useCallback(
    (value: string) => {
      setDurationInput(value)
      const parsed = parseTimecodeToSeconds(value)
      if (parsed === null) return
      const clampedDur = Math.max(1, parsed)
      const nextEnd = startSec + clampedDur
      setEndSec(nextEnd)
      setEndInput(formatSecondsToTimecode(nextEnd))
    },
    [startSec],
  )

  const triggerFiveSecondPreview = useCallback(() => {
    const previewStart = Math.floor(currentFrame / PREVIEW_FPS)
    const previewEnd = previewStart + 5
    setStartSec(previewStart)
    setEndSec(previewEnd)
    setStartInput(formatSecondsToTimecode(previewStart))
    setEndInput(formatSecondsToTimecode(previewEnd))
    setDurationInput('00:00:05')
    setQuickPreviewNote(`5-second instant preview range locked: ${formatSecondsToTimecode(previewStart)} -> ${formatSecondsToTimecode(previewEnd)}`)
    onQuickPreviewRange?.(previewStart, 5)
  }, [currentFrame, onQuickPreviewRange])

  const toggleSpanEnabled = useCallback((id: string) => {
    setSpans((prev) =>
      prev.map((span) => (span.id === id ? { ...span, enabled: !span.enabled } : span)),
    )
  }, [])

  const handleViewportMouseDown = useCallback(
    (event: MouseEvent<HTMLDivElement>) => {
      if (!roiBrushActive || !viewportRef.current) return
      const rect = viewportRef.current.getBoundingClientRect()
      const x = Math.min(100, Math.max(0, ((event.clientX - rect.left) / rect.width) * 100))
      const y = Math.min(100, Math.max(0, ((event.clientY - rect.top) / rect.height) * 100))
      setDraftRoi({ x0: x, y0: y, x1: x, y1: y })
    },
    [roiBrushActive],
  )

  const handleViewportMouseMove = useCallback(
    (event: MouseEvent<HTMLDivElement>) => {
      if (!draftRoi || !viewportRef.current) return
      const rect = viewportRef.current.getBoundingClientRect()
      const x = Math.min(100, Math.max(0, ((event.clientX - rect.left) / rect.width) * 100))
      const y = Math.min(100, Math.max(0, ((event.clientY - rect.top) / rect.height) * 100))
      setDraftRoi((prev) => (prev ? { ...prev, x1: x, y1: y } : null))
    },
    [draftRoi],
  )

  const handleViewportMouseUp = useCallback(() => {
    if (!draftRoi) return
    const x = Math.min(draftRoi.x0, draftRoi.x1)
    const y = Math.min(draftRoi.y0, draftRoi.y1)
    const w = Math.abs(draftRoi.x1 - draftRoi.x0)
    const h = Math.abs(draftRoi.y1 - draftRoi.y0)
    if (w >= 3 && h >= 3) {
      setManualRois((prev) => [
        ...prev,
        {
          id: `roi-${Date.now().toString(36)}`,
          x: Math.round(x * 10) / 10,
          y: Math.round(y * 10) / 10,
          w: Math.round(w * 10) / 10,
          h: Math.round(h * 10) / 10,
        },
      ])
    }
    setDraftRoi(null)
  }, [draftRoi])

  const beforeLabel = sourcePath ? sourcePath.split(/[\\/]/).pop() : 'Preview Frame'
  const afterLabel =
    activeSpan.kind === 'clean_passthrough'
      ? 'Lossless Stream-Copy'
      : activeSpan.kind === 'prior_demosaic_rescue'
        ? 'Guided Re-Anchor LTX + SeedVR2'
        : 'LTX-2.5 + Feathered Seam'

  const renderBeforeScene = () => (
    <div className="nle-synthetic-scene nle-scene-source">
      <div className="nle-scene-grid" />
      <div className="nle-scene-subject" />
      {activeSpan.kind !== 'clean_passthrough' ? (
        <div
          className={`nle-source-artifact ${
            activeSpan.kind === 'prior_demosaic_rescue'
              ? 'nle-artifact-blur'
              : 'nle-artifact-mosaic'
          }`}
        />
      ) : null}
      <span className="nle-scene-badge nle-scene-badge-before">
        BEFORE · {beforeLabel} ({activeSpan.label})
      </span>
    </div>
  )

  const renderAfterScene = () => (
    <div className="nle-synthetic-scene nle-scene-restored">
      <div className="nle-scene-grid" />
      <div className="nle-scene-subject" />
      <span className="nle-scene-badge nle-scene-badge-after">
        AFTER · {afterLabel}
      </span>
    </div>
  )

  return (
    <div className="m3-timeline-scope">
      <style>{M3_TIMELINE_CSS}</style>
      <FxSurface3D accent="violet" intensity="subtle" className="nle-preview-card">
        <div className="nle-card-header">
          <div>
            <p className="nle-eyebrow">Interactive Comparison &amp; Span Timeline</p>
            <h3>Before / After Split Preview &amp; Continuous Span Heatmap</h3>
          </div>
          <div className="nle-toolbar-pills">
            <span className="nle-metric-pill nle-metric-emerald">
              Zero-AI Skip: <strong>{cleanRatioPercent}%</strong>
            </span>
            <span className="nle-metric-pill nle-metric-cyan">
              Frame <strong>{currentFrame}</strong> / {TOTAL_PREVIEW_FRAMES - 1}
            </span>
            <button
              type="button"
              className={`nle-chip-btn${roiBrushActive ? ' nle-chip-btn-active' : ''}`}
              onClick={() => setRoiBrushActive((prev) => !prev)}
            >
              {roiBrushActive ? 'ROI Box Brush: ON' : 'Paint Manual ROI'}
            </button>
            {manualRois.length > 0 ? (
              <button
                type="button"
                className="nle-chip-btn"
                onClick={() => setManualRois([])}
              >
                Clear ROIs ({manualRois.length})
              </button>
            ) : null}
          </div>
        </div>

        {/* Before / After View Mode Segmented Toggle */}
        <div className="m3-viewmode-bar" role="group" aria-label="Before and after view mode">
          {PREVIEW_VIEW_MODES.map((mode) => {
            const active = viewMode === mode.id
            return (
              <button
                key={mode.id}
                type="button"
                aria-pressed={active}
                className={`m3-viewmode-btn${active ? ' m3-viewmode-btn-active' : ''}`}
                onClick={() => setViewMode(mode.id)}
              >
                {mode.label}
              </button>
            )
          })}
        </div>

        {/* Comparison Viewport */}
        <div
          ref={viewportRef}
          className={`nle-split-viewport${roiBrushActive ? ' nle-split-viewport-brush' : ''}`}
          data-view-mode={viewMode}
          onMouseDown={handleViewportMouseDown}
          onMouseMove={handleViewportMouseMove}
          onMouseUp={handleViewportMouseUp}
          onMouseLeave={handleViewportMouseUp}
        >
          <div className="nle-split-stage" style={{ transform: `scale(${zoom})` }}>
            {viewMode === 'side-by-side' ? (
              <div className="m3-sbs-grid">
                <div className="m3-sbs-pane">{renderBeforeScene()}</div>
                <div className="m3-sbs-pane">{renderAfterScene()}</div>
              </div>
            ) : null}

            {viewMode === 'before' ? (
              <div className="nle-split-layer nle-split-before">{renderBeforeScene()}</div>
            ) : null}

            {viewMode === 'after' ? (
              <div className="nle-split-layer nle-split-after">{renderAfterScene()}</div>
            ) : null}

            {viewMode === 'split' ? (
              <>
                <div className="nle-split-layer nle-split-after">{renderAfterScene()}</div>
                <div
                  className="nle-split-layer nle-split-before"
                  style={{ clipPath: `inset(0 ${100 - splitPercent}% 0 0)` }}
                >
                  {renderBeforeScene()}
                </div>
              </>
            ) : null}

            {/* Manual ROI Boxes */}
            {manualRois.map((roi) => (
              <div
                key={roi.id}
                className="nle-roi-box"
                style={{
                  left: `${roi.x}%`,
                  top: `${roi.y}%`,
                  width: `${roi.w}%`,
                  height: `${roi.h}%`,
                }}
              >
                <span className="nle-roi-tag">Manual Rescue ROI</span>
              </div>
            ))}
            {draftRoi ? (
              <div
                className="nle-roi-box nle-roi-box-draft"
                style={{
                  left: `${Math.min(draftRoi.x0, draftRoi.x1)}%`,
                  top: `${Math.min(draftRoi.y0, draftRoi.y1)}%`,
                  width: `${Math.abs(draftRoi.x1 - draftRoi.x0)}%`,
                  height: `${Math.abs(draftRoi.y1 - draftRoi.y0)}%`,
                }}
              />
            ) : null}
          </div>

          {/* Vertical Split Handle (only in Split Wipe mode) */}
          {viewMode === 'split' ? (
            <div
              className="nle-split-divider"
              style={{ left: `${splitPercent}%` }}
              aria-hidden="true"
            >
              <span className="nle-split-knob">⇆</span>
            </div>
          ) : null}
        </div>

        {/* Scrub & Split Controls */}
        <div className="nle-transport-row">
          <div className="nle-transport-buttons">
            <button
              type="button"
              className="nle-chip-btn"
              onClick={() => setCurrentFrame((f) => Math.max(0, f - 1))}
              aria-label="Previous frame"
            >
              ◀ Step
            </button>
            <button
              type="button"
              className="nle-chip-btn nle-chip-btn-primary"
              onClick={() => setPlaying((p) => !p)}
              disabled={visualPaused}
            >
              {visualPaused ? 'Preview Paused (Saver)' : playing ? '⏸ Pause' : '▶ Play Scrub'}
            </button>
            <button
              type="button"
              className="nle-chip-btn"
              onClick={() => setCurrentFrame((f) => Math.min(TOTAL_PREVIEW_FRAMES - 1, f + 1))}
              aria-label="Next frame"
            >
              Step ▶
            </button>
          </div>

          <label className="nle-slider-inline">
            <span>Split {splitPercent}%</span>
            <input
              type="range"
              min={0}
              max={100}
              value={splitPercent}
              disabled={viewMode !== 'split'}
              onChange={(e) => setSplitPercent(Number(e.target.value))}
              aria-label="Before and after split slider"
            />
          </label>

          <div className="nle-zoom-group" role="group" aria-label="Preview zoom">
            {[1, 1.5, 2, 4].map((level) => (
              <button
                key={level}
                type="button"
                className={`nle-chip-btn${zoom === level ? ' nle-chip-btn-active' : ''}`}
                onClick={() => setZoom(level)}
              >
                {level}×
              </button>
            ))}
          </div>
        </div>

        {/* Continuous Span Heatmap Timeline */}
        <div className="nle-heatmap-section">
          <div className="nle-heatmap-header">
            <span className="nle-heatmap-title">Continuous Span Heatmap Timeline (Click to seek · Toggle to skip)</span>
            <div className="nle-heatmap-legend">
              <span className="legend-dot legend-clean">Clean Skip</span>
              <span className="legend-dot legend-mosaic">Mosaic LTX</span>
              <span className="legend-dot legend-rescue">Prior-Demosaic Rescue</span>
              <span className="legend-dot legend-verified">Verified</span>
              <span className="legend-dot legend-retry">Retry / Flagged</span>
            </div>
          </div>

          <div className="nle-heatmap-track" role="region" aria-label="Continuous span heatmap">
            {spans.map((span) => {
              const widthPct = ((span.endFrame - span.startFrame + 1) / TOTAL_PREVIEW_FRAMES) * 100
              const leftPct = (span.startFrame / TOTAL_PREVIEW_FRAMES) * 100
              const isSelected = activeSpan.id === span.id
              return (
                <button
                  key={span.id}
                  type="button"
                  className={`nle-heatmap-segment nle-span-${span.kind}${!span.enabled ? ' nle-span-disabled' : ''}${isSelected ? ' nle-span-selected' : ''}`}
                  style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                  onClick={() => setCurrentFrame(Math.round((span.startFrame + span.endFrame) / 2))}
                  onMouseEnter={() => setHoveredSpanId(span.id)}
                  onMouseLeave={() => setHoveredSpanId(null)}
                  title={`${span.label} · Frames ${span.startFrame}-${span.endFrame} (Shot ${span.shotId})`}
                >
                  <span className="nle-span-mini-label">
                    {span.startFrame}–{span.endFrame}
                  </span>
                </button>
              )
            })}
            <div
              className="nle-playhead"
              style={{ left: `${(currentFrame / (TOTAL_PREVIEW_FRAMES - 1)) * 100}%` }}
              aria-hidden="true"
            />
          </div>

          <div className="nle-span-inspector">
            <div className="nle-span-inspector-meta">
              <strong>{(hoveredSpan ?? activeSpan).label}</strong>
              <span>
                Frames {(hoveredSpan ?? activeSpan).startFrame}–{(hoveredSpan ?? activeSpan).endFrame} · Shot #{(hoveredSpan ?? activeSpan).shotId}
                {(hoveredSpan ?? activeSpan).confidence !== null
                  ? ` · Confidence ${Math.round(((hoveredSpan ?? activeSpan).confidence ?? 0) * 100)}%`
                  : ' · 0% AI Inference'}
              </span>
            </div>
            <button
              type="button"
              className="nle-chip-btn"
              onClick={() => toggleSpanEnabled(activeSpan.id)}
            >
              {activeSpan.enabled ? 'Disable Active Span (Force Passthrough)' : 'Re-Enable Active Span'}
            </button>
          </div>
        </div>

        {/* Dual-Sync Time Picker (Start + End <-> Start + Duration) + 5s Preview */}
        <div className="nle-timesync-bar">
          <label className="nle-time-field">
            <span>Start Time</span>
            <input
              type="text"
              value={startInput}
              onChange={(e) => handleStartChange(e.target.value)}
              placeholder="00:00:00"
            />
          </label>
          <label className="nle-time-field">
            <span>End Time (Auto-Synced)</span>
            <input
              type="text"
              value={endInput}
              onChange={(e) => handleEndChange(e.target.value)}
              placeholder="00:00:40"
            />
          </label>
          <label className="nle-time-field">
            <span>Duration (Auto-Synced)</span>
            <input
              type="text"
              value={durationInput}
              onChange={(e) => handleDurationChange(e.target.value)}
              placeholder="00:00:40"
            />
          </label>
          <div className="nle-timesync-actions">
            <button
              type="button"
              className="nle-chip-btn nle-chip-btn-primary"
              onClick={triggerFiveSecondPreview}
            >
              ⚡ 5-Second Instant Preview
            </button>
            {onJumpToScan ? (
              <button type="button" className="nle-chip-btn" onClick={onJumpToScan}>
                Run Real Scan on Range
              </button>
            ) : null}
          </div>
        </div>
        {quickPreviewNote ? <p className="nle-inline-note">{quickPreviewNote}</p> : null}
      </FxSurface3D>
    </div>
  )
}
