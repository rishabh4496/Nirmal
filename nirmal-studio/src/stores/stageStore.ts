/**
 * Transient external stores for 60-120 Hz Studio state.
 *
 * Two consumption paths:
 *  - `use*Store(selector)` re-renders a React component only when its selected slice changes.
 *  - `subscribeTransientSlice(store, selector, onFrame)` bypasses React entirely and delivers
 *    at most one update per animation frame for direct DOM/Canvas writes.
 */
import { useRef, useSyncExternalStore } from 'react'
import type {
  ExternalStore,
  MediaBinItem,
  StageViewportState,
  ZoomPreset,
} from '../contracts/opticalStudioContract.ts'
import type { CompareMode, CompareRunSnapshot, CompareRunsManager, CompareSlot } from '../lib/compareRuns.ts'
import type { ManualBrushStroke } from '../lib/telemetry_types.ts'

export type EqualityFn<T> = (a: T, b: T) => boolean

export function createTransientStore<T extends object>(initial: T): ExternalStore<T> {
  let state = { ...initial }
  const listeners = new Set<(next: T, prev: T) => void>()
  return {
    getState: () => state,
    setState: (partial) => {
      const prev = state
      const patch = typeof partial === 'function' ? partial(prev) : partial
      // A patch that changes nothing notifies nobody: pointer streams often repeat values.
      const changed = (Object.keys(patch) as Array<keyof T>).some((key) => !Object.is(prev[key], patch[key]))
      if (!changed) return
      state = { ...prev, ...patch }
      for (const listener of listeners) listener(state, prev)
    },
    subscribe: (listener) => {
      listeners.add(listener)
      return () => {
        listeners.delete(listener)
      }
    },
  }
}

/** One-level equality for selectors that build a fresh object or array per call. */
export function shallowEqual<T>(a: T, b: T): boolean {
  if (Object.is(a, b)) return true
  if (typeof a !== 'object' || typeof b !== 'object' || a === null || b === null) return false
  const keys = Object.keys(a) as Array<keyof T>
  if (keys.length !== Object.keys(b).length) return false
  return keys.every((key) => Object.prototype.hasOwnProperty.call(b, key) && Object.is(a[key], b[key]))
}

/**
 * Selectors that build a fresh object or array per call compare one level deep by default, so
 * a re-render without a real change returns the cached value instead of looping.
 */
export function useTransientSelector<T extends object, U>(
  store: ExternalStore<T>,
  selector: (state: T) => U,
  isEqual: EqualityFn<U> = shallowEqual,
): U {
  const cache = useRef<{ state: T; selector: (state: T) => U; value: U } | null>(null)
  const getSnapshot = () => {
    const state = store.getState()
    const last = cache.current
    if (last && last.state === state && last.selector === selector) return last.value
    const next = selector(state)
    const value = last && isEqual(last.value, next) ? last.value : next
    cache.current = { state, selector, value }
    return value
  }
  // Nirmal Studio has no server render to hydrate, so the server snapshot is the live one.
  return useSyncExternalStore(store.subscribe, getSnapshot, getSnapshot)
}

export interface FrameScheduler {
  request: (callback: () => void) => number
  cancel: (handle: number) => void
}

function defaultFrameScheduler(): FrameScheduler {
  if (typeof requestAnimationFrame === 'function') {
    return { request: (cb) => requestAnimationFrame(() => cb()), cancel: (h) => cancelAnimationFrame(h) }
  }
  return {
    request: (cb) => setTimeout(cb, 16) as unknown as number,
    cancel: (h) => clearTimeout(h),
  }
}

export interface TransientSliceOptions<U> {
  isEqual?: EqualityFn<U>
  scheduler?: FrameScheduler
  /** Deliver the current value synchronously on subscribe (to initialise a DOM node). */
  immediate?: boolean
}

export function subscribeTransientSlice<T extends object, U>(
  store: ExternalStore<T>,
  selector: (state: T) => U,
  onFrame: (value: U, previous: U) => void,
  options: TransientSliceOptions<U> = {},
): () => void {
  const isEqual = options.isEqual ?? Object.is
  const scheduler = options.scheduler ?? defaultFrameScheduler()
  let delivered = selector(store.getState())
  let latest = delivered
  let handle: number | null = null

  const flush = () => {
    handle = null
    if (isEqual(delivered, latest)) return
    const previous = delivered
    delivered = latest
    onFrame(delivered, previous)
  }

  const unsubscribe = store.subscribe((state) => {
    const next = selector(state)
    if (isEqual(latest, next)) return
    latest = next
    if (handle === null) handle = scheduler.request(flush)
  })

  if (options.immediate) onFrame(delivered, delivered)

  return () => {
    unsubscribe()
    if (handle !== null) scheduler.cancel(handle)
    handle = null
  }
}

export const INITIAL_STAGE_STATE: StageViewportState = {
  activeMedia: null,
  mediaBin: [],
  zoom: 1,
  zoomPreset: 'fit',
  panX: 0,
  panY: 0,
  compareEnabled: false,
  compareMode: 'source_vs_live',
  splitCurtainX: 0.5,
  loupeEnabled: false,
  loupeX: 0.5,
  loupeY: 0.5,
  loupeZoom: 2,
  paintActive: false,
  brushRadiusPx: 28,
  brushErase: false,
  propagateMode: 'none',
  manualStrokes: [],
  cropBox: null,
  instantPhase: 'idle',
  livePreviewUrl: null,
  livePreviewTier: null,
  livePreviewElapsedMs: null,
  pinnedSnapshotA: null,
  pinnedSnapshotB: null,
}

export const stageStore = createTransientStore<StageViewportState>(INITIAL_STAGE_STATE)

export function useStageStore<U = StageViewportState>(
  selector: (state: StageViewportState) => U = (s) => s as unknown as U,
  isEqual?: EqualityFn<U>,
): U {
  return useTransientSelector(stageStore, selector, isEqual)
}

export const MIN_ZOOM = 0.1
export const MAX_ZOOM = 16

const clamp = (value: number, min: number, max: number): number =>
  Number.isFinite(value) ? Math.min(max, Math.max(min, value)) : min
const clamp01 = (value: number): number => clamp(value, 0, 1)
const mediaKey = (path: string): string => path.replace(/\\/g, '/').toLowerCase()

/** Object URLs created for browser-picked files. Revoked once no bin item still references them. */
const trackedBlobUrls = new Set<string>()

export function trackBlobUrl(url: string): void {
  if (url.startsWith('blob:')) trackedBlobUrls.add(url)
}

/** Revokes tracked blob: URLs that no media bin item, or the active item, still references. */
export function pruneBlobUrls(): void {
  if (trackedBlobUrls.size === 0) return
  const live = new Set<string>()
  const { mediaBin, activeMedia } = stageStore.getState()
  for (const item of activeMedia ? [...mediaBin, activeMedia] : mediaBin) {
    live.add(item.path)
    if (item.thumbnailUrl) live.add(item.thumbnailUrl)
  }
  for (const url of [...trackedBlobUrls]) {
    if (live.has(url)) continue
    trackedBlobUrls.delete(url)
    URL.revokeObjectURL(url)
  }
}

/** Per-media viewport data; none of it is meaningful for a different source. */
const mediaBoundReset = (): Partial<StageViewportState> => ({
  zoom: 1,
  zoomPreset: 'fit',
  panX: 0,
  panY: 0,
  manualStrokes: [],
  cropBox: null,
  instantPhase: 'idle',
  livePreviewUrl: null,
  livePreviewTier: null,
  livePreviewElapsedMs: null,
  pinnedSnapshotA: null,
  pinnedSnapshotB: null,
  compareMode: 'source_vs_live',
})

function nearestPreset(zoom: number): ZoomPreset {
  return ([1, 2, 4] as const).reduce((best, value) => (
    Math.abs(value - zoom) < Math.abs(best - zoom) ? value : best
  ))
}

let strokeSequence = 0
let openStrokeId: string | null = null
let redoStack: ManualBrushStroke[] = []

export const stageActions = {
  /** Adds new paths only; selects the first item when nothing is active. */
  addMedia(items: MediaBinItem | MediaBinItem[]): void {
    const incoming = Array.isArray(items) ? items : [items]
    const { mediaBin, activeMedia } = stageStore.getState()
    const seen = new Set(mediaBin.map((item) => mediaKey(item.path)))
    const added = incoming.filter((item) => {
      const key = mediaKey(item.path)
      if (seen.has(key)) return false
      seen.add(key)
      return true
    })
    if (added.length === 0) return
    stageStore.setState({ mediaBin: [...mediaBin, ...added] })
    if (!activeMedia) stageActions.selectMedia(added[0]!.id)
  },
  selectMedia(id: string): MediaBinItem | null {
    const { mediaBin, activeMedia } = stageStore.getState()
    const next = mediaBin.find((item) => item.id === id) ?? null
    if (!next || next === activeMedia) return next
    openStrokeId = null
    redoStack = []
    stageStore.setState({ ...mediaBoundReset(), activeMedia: next })
    return next
  },
  removeMedia(id: string): void {
    const { mediaBin, activeMedia } = stageStore.getState()
    const index = mediaBin.findIndex((item) => item.id === id)
    if (index < 0) return
    const remaining = mediaBin.filter((item) => item.id !== id)
    if (activeMedia?.id !== id) {
      stageStore.setState({ mediaBin: remaining })
    } else {
      openStrokeId = null
      redoStack = []
      stageStore.setState({
        ...mediaBoundReset(),
        mediaBin: remaining,
        activeMedia: remaining[Math.min(index, remaining.length - 1)] ?? null,
      })
    }
    pruneBlobUrls()
  },
  clearMedia(): void {
    openStrokeId = null
    redoStack = []
    stageStore.setState({ ...mediaBoundReset(), mediaBin: [], activeMedia: null })
    pruneBlobUrls()
  },
  /**
   * Merges metadata learned after import (probed size, duration, or a staged core path) into one
   * bin item and into the active item when they are the same. Ignores ids that are not in the bin.
   */
  patchMedia(id: string, patch: Partial<MediaBinItem>): MediaBinItem | null {
    const { mediaBin, activeMedia } = stageStore.getState()
    const index = mediaBin.findIndex((item) => item.id === id)
    if (index < 0) return null
    const next: MediaBinItem = { ...mediaBin[index]!, ...patch }
    const nextBin = mediaBin.slice()
    nextBin[index] = next
    stageStore.setState({
      mediaBin: nextBin,
      activeMedia: activeMedia?.id === id ? next : activeMedia,
    })
    return next
  },

  /** `fit` leaves the scale to the stage; numeric presets are absolute source scales. */
  setZoomPreset(preset: ZoomPreset): void {
    stageStore.setState({ zoomPreset: preset, zoom: preset === 'fit' ? 1 : preset, panX: 0, panY: 0 })
  },
  /**
   * Zooms while keeping the image point under the cursor fixed. Cursor and pan are screen
   * pixels relative to the viewport centre. Pass `currentScale` when leaving `fit`, where
   * the effective on-screen scale is computed by the stage rather than stored here.
   */
  zoomAtCursor(factor: number, cursorX: number, cursorY: number, currentScale?: number): void {
    const { zoom, panX, panY } = stageStore.getState()
    const from = currentScale && currentScale > 0 ? currentScale : zoom
    const to = clamp(from * factor, MIN_ZOOM, MAX_ZOOM)
    const ratio = to / from
    stageStore.setState({
      zoom: to,
      zoomPreset: nearestPreset(to),
      panX: cursorX - (cursorX - panX) * ratio,
      panY: cursorY - (cursorY - panY) * ratio,
    })
  },
  panBy(dx: number, dy: number): void {
    const { panX, panY } = stageStore.getState()
    stageStore.setState({ panX: panX + dx, panY: panY + dy })
  },
  resetView(): void {
    stageActions.setZoomPreset('fit')
  },

  setCompareEnabled(compareEnabled: boolean): void {
    stageStore.setState({ compareEnabled })
  },
  setCompareMode(compareMode: CompareMode): void {
    stageStore.setState({ compareMode })
  },
  setSplitCurtain(x: number): void {
    stageStore.setState({ splitCurtainX: clamp01(x) })
  },
  setLoupeEnabled(loupeEnabled: boolean): void {
    stageStore.setState({ loupeEnabled })
  },
  moveLoupe(x: number, y: number): void {
    stageStore.setState({ loupeX: clamp01(x), loupeY: clamp01(y) })
  },
  setLoupeZoom(zoom: number): void {
    stageStore.setState({ loupeZoom: clamp(zoom, 1.5, 12) })
  },

  setPaintActive(paintActive: boolean): void {
    if (!paintActive) openStrokeId = null
    stageStore.setState({ paintActive })
  },
  setBrushRadius(radiusPx: number): void {
    stageStore.setState({ brushRadiusPx: clamp(Math.round(radiusPx), 2, 256) })
  },
  setBrushErase(brushErase: boolean): void {
    stageStore.setState({ brushErase })
  },
  setPropagateMode(propagateMode: StageViewportState['propagateMode']): void {
    stageStore.setState({ propagateMode })
  },
  /** `point` is normalized [0, 1] source coordinates, as the API v2 brush contract requires. */
  beginStroke(frameIndex: number, point: [number, number]): string {
    const { manualStrokes, brushRadiusPx, brushErase, propagateMode } = stageStore.getState()
    strokeSequence += 1
    const strokeId = `stroke-${Date.now().toString(36)}-${strokeSequence}`
    openStrokeId = strokeId
    redoStack = []
    stageStore.setState({
      manualStrokes: [...manualStrokes, {
        stroke_id: strokeId,
        frame_index: Math.max(0, Math.trunc(frameIndex)),
        propagate_mode: propagateMode,
        points: [[clamp01(point[0]), clamp01(point[1])]],
        radius_px: brushRadiusPx,
        erase: brushErase,
      }],
    })
    return strokeId
  },
  extendStroke(point: [number, number]): void {
    if (openStrokeId === null) return
    const { manualStrokes } = stageStore.getState()
    const last = manualStrokes[manualStrokes.length - 1]
    if (!last || last.stroke_id !== openStrokeId) return
    const x = clamp01(point[0])
    const y = clamp01(point[1])
    const tail = last.points[last.points.length - 1]
    if (tail && tail[0] === x && tail[1] === y) return
    stageStore.setState({
      manualStrokes: [...manualStrokes.slice(0, -1), { ...last, points: [...last.points, [x, y]] }],
    })
  },
  endStroke(): void {
    openStrokeId = null
  },
  undoStroke(): void {
    const { manualStrokes } = stageStore.getState()
    const last = manualStrokes[manualStrokes.length - 1]
    if (!last) return
    openStrokeId = null
    redoStack.push(last)
    stageStore.setState({ manualStrokes: manualStrokes.slice(0, -1) })
  },
  redoStroke(): void {
    const stroke = redoStack.pop()
    if (stroke) stageStore.setState({ manualStrokes: [...stageStore.getState().manualStrokes, stroke] })
  },
  clearStrokes(): void {
    openStrokeId = null
    redoStack = []
    if (stageStore.getState().manualStrokes.length > 0) stageStore.setState({ manualStrokes: [] })
  },
  setCropBox(cropBox: StageViewportState['cropBox']): void {
    stageStore.setState({ cropBox })
  },

  setInstantPreview(patch: Partial<Pick<StageViewportState,
    'instantPhase' | 'livePreviewUrl' | 'livePreviewTier' | 'livePreviewElapsedMs'>>): void {
    stageStore.setState(patch)
  },
  resetInstantPreview(): void {
    stageStore.setState({
      instantPhase: 'idle', livePreviewUrl: null, livePreviewTier: null, livePreviewElapsedMs: null,
    })
  },

  pinSnapshot(slot: CompareSlot, snapshot: CompareRunSnapshot | null): void {
    stageStore.setState(slot === 'A' ? { pinnedSnapshotA: snapshot } : { pinnedSnapshotB: snapshot })
  },
  /** Mirrors a compare-runs manager (which owns Blob URL lifetimes) into the stage. */
  bindCompareRuns(manager: CompareRunsManager): () => void {
    const mirror = () => stageStore.setState({
      compareMode: manager.getState().mode,
      pinnedSnapshotA: manager.getSlotSnapshot('A'),
      pinnedSnapshotB: manager.getSlotSnapshot('B'),
    })
    mirror()
    return manager.subscribe(mirror)
  },
  reset(): void {
    openStrokeId = null
    redoStack = []
    stageStore.setState(INITIAL_STAGE_STATE)
  },
}
