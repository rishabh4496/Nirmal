/** Manual brush stroke bookkeeping shared by PaintSurface and PaintBar. */
import { queueStore, stageStore, timelineStore } from '../stores/index.ts'
import type { CoverageMode, ManualBrushStroke } from '../lib/telemetry_types.ts'
import { spanAt } from './transport.ts'

/** Set only while painting is what switched coverage to manual, never for the user's own choice. */
let coverageBeforeBrush: CoverageMode | null = null
/** True while this module writes coverage itself, so its own writes are not read as user choices. */
let writingCoverage = false

/**
 * Forgets the coverage mode that painting replaced. Call it when the user picks a coverage mode
 * directly: the brush must not later restore the mode the user just moved away from.
 */
export function noteUserCoverage(): void {
  coverageBeforeBrush = null
}

function setCoverage(coverageMode: CoverageMode): void {
  writingCoverage = true
  try {
    queueStore.setState({ coverageMode })
  } finally {
    writingCoverage = false
  }
}

queueStore.subscribe((state, prev) => {
  if (!writingCoverage && state.coverageMode !== prev.coverageMode) noteUserCoverage()
})

export function strokeCoversFrame(stroke: ManualBrushStroke, frame: number): boolean {
  const start = stroke.start_frame ?? stroke.frame_index
  const end = stroke.end_frame ?? stroke.frame_index
  return frame >= start && frame <= end
}

/** Exact equality of two boxes. A drag that ends where it began must not count as an edit. */
export function sameBox(a: readonly number[], b: readonly number[]): boolean {
  return a.length === b.length && a.every((value, index) => value === b[index])
}

/**
 * Snaps a brush centre (source px) so its rim meets the nearest reachable edge. Every edge is
 * considered, and the closest candidate wins, so the result does not depend on edge order.
 */
export function nearestMagnet(value: number, edges: readonly number[], radius: number, size: number, reach = 0.25): number {
  let best = value
  let bestDistance = radius * reach
  for (const edge of edges) {
    for (const target of [edge - radius, edge + radius]) {
      if (target < 0 || target > size) continue
      const distance = Math.abs(value - target)
      if (distance <= bestDistance) {
        best = target
        bestDistance = distance
      }
    }
  }
  return best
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
    setCoverage('manual_brush')
  }
  stageStore.setState({ manualStrokes: [...manualStrokes, stroke] })
}

function restoreCoverageIfEmpty(strokes: ManualBrushStroke[]): void {
  if (strokes.length > 0 || coverageBeforeBrush === null) return
  if (queueStore.getState().coverageMode === 'manual_brush') {
    setCoverage(coverageBeforeBrush)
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
