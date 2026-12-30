import {
  useCallback,
  useEffect,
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

const M3_TIMELINE_CSS = `
.m3-timeline-scope .nle-card-header h3,
.m3-timeline-scope .nle-heatmap-title,
.m3-timeline-scope .nle-span-inspector-meta strong {
  color: var(--nrm-text-primary);
}

.m3-timeline-scope .nle-heatmap-legend,
.m3-timeline-scope .nle-span-inspector-meta span,
.m3-timeline-scope .nle-slider-inline,
.m3-timeline-scope .nle-time-field {
  color: var(--nrm-text-muted);
}

.m3-timeline-scope .nle-span-inspector {
  background: var(--nrm-bg-raised);
  border-color: var(--nrm-border);
}

.m3-timeline-scope .nle-heatmap-track {
  background: var(--nrm-bg-matte);
  border-color: var(--nrm-border);
}

.m3-timeline-scope .nle-heatmap-track-empty {
  display: flex;
  align-items: center;
  min-height: 26px;
  padding: 0 8px;
  color: var(--nrm-text-muted);
  font-size: 12px;
  line-height: 1.4;
}

.m3-timeline-scope .nle-time-field input {
  background: var(--nrm-control-bg);
  border-color: var(--nrm-border);
  color: var(--nrm-text-primary);
  border-radius: var(--nrm-radius-md, 6px);
}

.m3-timeline-scope .nle-chip-btn {
  background: var(--nrm-bg-raised);
  border-color: var(--nrm-border);
  color: var(--nrm-text-primary);
  border-radius: var(--nrm-radius-pill, 9999px);
}

.m3-timeline-scope .nle-chip-btn-primary,
.m3-timeline-scope .nle-chip-btn-active {
  background: var(--nrm-accent);
  border-color: var(--nrm-accent);
  color: var(--nrm-on-accent);
}

html[data-nirmal-theme="paper"] .m3-timeline-scope .nle-metric-pill {
  background: var(--nrm-bg-raised);
  color: var(--nrm-text-primary);
}

html[data-nirmal-theme="paper"] .m3-timeline-scope .nle-metric-emerald {
  border-color: var(--nrm-success);
  color: var(--nrm-success);
}

html[data-nirmal-theme="paper"] .m3-timeline-scope .nle-metric-cyan {
  border-color: var(--nrm-accent);
  color: var(--nrm-accent);
}

.m3-viewmode-bar {
  display: inline-flex;
  flex-wrap: wrap;
  gap: 6px;
  padding: 4px;
  border-radius: var(--nrm-radius-pill, 9999px);
  background: var(--nrm-bg-raised);
  border: 1px solid var(--nrm-border);
  margin-bottom: 12px;
}

.m3-viewmode-btn {
  padding: 6px 13px;
  border-radius: var(--nrm-radius-pill, 9999px);
  border: 1px solid transparent;
  background: transparent;
  color: var(--nrm-text-muted);
  font-size: 0.78rem;
  font-weight: 700;
  cursor: pointer;
  transition: background 140ms ease-out, color 140ms ease-out;
}

.m3-viewmode-btn:hover {
  color: var(--nrm-text-primary);
}

.m3-viewmode-btn-active {
  background: var(--nrm-accent);
  color: var(--nrm-on-accent);
}

.m3-sbs-grid {
  position: relative;
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 2px;
  width: 100%;
  height: 100%;
  background: var(--nrm-border);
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
  const afterLabel = 'Preview comparison'

  const renderBeforeScene = () => (
    <div className="nle-synthetic-scene nle-scene-source">
      <div className="nle-scene-grid" />
      <div className="nle-scene-subject" />
      <span className="nle-scene-badge nle-scene-badge-before">
        BEFORE · {beforeLabel}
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
            <p className="nle-eyebrow">Interactive comparison preview</p>
            <h3>Before / After Split Preview</h3>
          </div>
          <div className="nle-toolbar-pills">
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
              <span className="nle-split-knob">
                <svg width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                  <path d="M5.5 3 2.5 6l3 3M10.5 13l3-3-3-3M2.5 6h11M13.5 10h-11" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
              </span>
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
              Previous
            </button>
            <button
              type="button"
              className="nle-chip-btn nle-chip-btn-primary"
              onClick={() => setPlaying((p) => !p)}
              disabled={visualPaused}
            >
              {visualPaused ? 'Preview Paused (Saver)' : playing ? 'Pause' : 'Play Scrub'}
            </button>
            <button
              type="button"
              className="nle-chip-btn"
              onClick={() => setCurrentFrame((f) => Math.min(TOTAL_PREVIEW_FRAMES - 1, f + 1))}
              aria-label="Next frame"
            >
              Next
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

        {/* A preview without a scan manifest must not imply detected spans. */}
        <div className="nle-heatmap-section">
          <div className="nle-heatmap-header">
            <span className="nle-heatmap-title">Detected mosaic spans</span>
          </div>
          <div className="nle-heatmap-track nle-heatmap-track-empty" role="status">
            No detected mosaic spans yet — run a Scan job to inspect spans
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
