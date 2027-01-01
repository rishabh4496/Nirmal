/** Manual brush stroke bookkeeping shared by PaintSurface and PaintBar. */
import { queueStore, stageStore, timelineStore } from '../stores'
import type { CoverageMode, ManualBrushStroke } from '../lib/telemetry_types'
import { spanAt } from './transport'

/** Set only while painting is what switched coverage to manual, never for the user's own choice. */
let coverageBeforeBrush: CoverageMode | null = null

export function strokeCoversFrame(stroke: ManualBrushStroke, frame: number): boolean {
  const start = stroke.start_frame ?? stroke.frame_index
  const end = stroke.end_frame ?? stroke.frame_index
  return frame >= start && frame <= end
}

/** Propagated strokes cover the selected span when it holds this frame, else the trim range. */
function propagationRange(frame: number): [number, number] {
  const { spans, selectedSpanId, trimInFrame, trimOutFrame } = timelineStore.getState()
  const selected = spans.find((s) => s.spanId === selectedSpanId)
  const span = selected && frame >= selected.startFrame && frame <= selected.endFrame
    ? selected
    : spanAt(spans, frame)
  if (span) return [span.startFrame, span.endFrame]
  return [Math.min(trimInFrame, frame), Math.max(trimOutFrame, frame)]
}

export function commitStroke(points: Array<[number, number]>): void {
  const { activeMedia, manualStrokes, brushRadiusPx, brushErase, propagateMode } = stageStore.getState()
  if (!activeMedia || points.length === 0) return
  const image = activeMedia.mediaKind === 'image'
  const frame = image ? 0 : timelineStore.getState().currentFrame
  const [start, end] = image || propagateMode === 'none' ? [frame, frame] : propagationRange(frame)
  const stroke: ManualBrushStroke = {
    stroke_id: crypto.randomUUID(),
    frame_index: frame,
    start_frame: start,
    end_frame: end,
    propagate_mode: image ? 'none' : propagateMode,
    points,
    radius_px: brushRadiusPx,
    erase: brushErase,
  }
  const { coverageMode } = queueStore.getState()
  if (coverageMode !== 'manual_brush') {
    coverageBeforeBrush = coverageMode
    queueStore.setState({ coverageMode: 'manual_brush' })
  }
  stageStore.setState({ manualStrokes: [...manualStrokes, stroke] })
}

function restoreCoverageIfEmpty(strokes: ManualBrushStroke[]): void {
  if (strokes.length > 0 || coverageBeforeBrush === null) return
  if (queueStore.getState().coverageMode === 'manual_brush') {
    queueStore.setState({ coverageMode: coverageBeforeBrush })
  }
  coverageBeforeBrush = null
}

export function undoStroke(): void {
  const strokes = stageStore.getState().manualStrokes.slice(0, -1)
  stageStore.setState({ manualStrokes: strokes })
  restoreCoverageIfEmpty(strokes)
}

export function clearStrokes(): void {
  stageStore.setState({ manualStrokes: [] })
  restoreCoverageIfEmpty([])
}
