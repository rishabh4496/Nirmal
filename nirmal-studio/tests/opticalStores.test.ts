import assert from 'node:assert/strict'
import { act, createElement, Fragment } from 'react'
import { createRoot } from 'react-dom/client'
import { after, before, beforeEach, describe, it } from 'node:test'

import type { MediaBinItem } from '../src/contracts/opticalStudioContract.ts'
import { createCompareRunsManager } from '../src/lib/compareRuns.ts'
import type { GpuPreflightStatus } from '../src/lib/telemetry_types.ts'
import {
  canonicalJobStateFromBatches,
  createTransientStore,
  deriveProblems,
  INITIAL_STAGE_STATE,
  loadThemeWorkspace,
  MAX_ZOOM,
  saveThemeWorkspace,
  shallowEqual,
  stageActions,
  stageStore,
  subscribeTransientSlice,
  telemetryActions,
  telemetryStore,
  THEME_STORAGE_KEY,
  themeActions,
  themeStore,
  timelineActions,
  timelineStore,
  useQueueStore,
  useStageStore,
  useTelemetryStore,
  useThemeStore,
  useTimelineStore,
  queueActions,
  type FrameScheduler,
} from '../src/stores/index.ts'

const image: MediaBinItem = {
  id: 'photo', path: 'F:\\Photos\\photo.png', name: 'photo.png', mediaKind: 'image', width: 800, height: 600,
  fps: null, frameCount: 1, durationSeconds: null, codec: null, thumbnailUrl: null, sizeBytes: 10,
}
const video: MediaBinItem = {
  ...image, id: 'clip', path: 'F:\\Videos\\clip.mp4', name: 'clip.mp4', mediaKind: 'video',
  fps: 30, frameCount: 300, durationSeconds: 10,
}

function manualScheduler() {
  const queued = new Map<number, () => void>()
  let next = 0
  const scheduler: FrameScheduler = {
    request: (callback) => {
      next += 1
      queued.set(next, callback)
      return next
    },
    cancel: (handle) => void queued.delete(handle),
  }
  return {
    scheduler,
    pending: () => queued.size,
    frame: () => {
      const callbacks = [...queued.values()]
      queued.clear()
      for (const callback of callbacks) callback()
    },
  }
}

function resetAll(): void {
  stageActions.reset()
  timelineActions.reset()
  telemetryActions.reset()
  queueActions.reset()
}

describe('transient store core', () => {
  it('notifies only when a patched value actually changes', () => {
    const store = createTransientStore({ a: 1, b: 'x' })
    let notifications = 0
    const stop = store.subscribe(() => { notifications += 1 })
    store.setState({ a: 1 })
    store.setState({})
    assert.equal(notifications, 0)
    store.setState((previous) => ({ a: previous.a + 1 }))
    assert.equal(notifications, 1)
    stop()
    store.setState({ a: 9 })
    assert.equal(notifications, 1)
  })

  it('compares one level deep in shallowEqual', () => {
    const shared = { n: 1 }
    assert.equal(shallowEqual({ a: 1, b: shared }, { a: 1, b: shared }), true)
    assert.equal(shallowEqual({ a: { n: 1 } }, { a: { n: 1 } }), false)
    assert.equal(shallowEqual([1, 2], [1, 2]), true)
    assert.equal(shallowEqual<object>({ a: undefined }, { b: undefined }), false)
  })

  it('coalesces bursts into one animation frame and ignores unrelated slices', () => {
    resetAll()
    const raf = manualScheduler()
    const seen: Array<[number, number]> = []
    const stop = subscribeTransientSlice(
      stageStore,
      (s) => s.splitCurtainX,
      (value, previous) => seen.push([value, previous]),
      { scheduler: raf.scheduler },
    )

    stageActions.setBrushRadius(60)
    assert.equal(raf.pending(), 0, 'an unrelated slice must not schedule a frame')

    for (let step = 1; step <= 120; step += 1) stageActions.setSplitCurtain(step / 240)
    assert.equal(raf.pending(), 1)
    assert.equal(seen.length, 0, 'nothing is delivered before the frame')
    raf.frame()
    assert.equal(seen.length, 0, 'the burst ends where it started, so nothing is delivered')

    stageActions.setSplitCurtain(0.9)
    raf.frame()
    assert.deepEqual(seen, [[0.9, 0.5]])

    stageActions.setSplitCurtain(0.1)
    stageActions.setSplitCurtain(0.9)
    raf.frame()
    assert.equal(seen.length, 1, 'a value that returns before the frame is not re-delivered')

    stageActions.setSplitCurtain(0.2)
    stop()
    assert.equal(raf.pending(), 0, 'unsubscribe cancels the pending frame')
    raf.frame()
    assert.equal(seen.length, 1)
  })

  it('can initialise a DOM node immediately on subscribe', () => {
    resetAll()
    const seen: number[] = []
    subscribeTransientSlice(timelineStore, (s) => s.currentFrame, (value) => seen.push(value), {
      immediate: true,
      scheduler: manualScheduler().scheduler,
    })()
    assert.deepEqual(seen, [0])
  })
})

describe('React selector isolation (real reconciler)', () => {
  const globals = globalThis as Record<string, unknown>
  let previousWindow: unknown

  before(() => {
    previousWindow = globals.window
    globals.IS_REACT_ACT_ENVIRONMENT = true
    // Probe components render null, so react-dom only needs a listenable container.
    globals.window = { event: undefined, HTMLIFrameElement: class {} }
  })
  after(() => {
    globals.window = previousWindow
    globals.IS_REACT_ACT_ENVIRONMENT = false
  })

  function container(): Element {
    const document = { nodeType: 9, addEventListener() {}, removeEventListener() {} }
    return {
      nodeType: 1, nodeName: 'DIV', tagName: 'DIV', ownerDocument: document, textContent: '',
      addEventListener() {}, removeEventListener() {},
    } as unknown as Element
  }

  it('re-renders only the components whose selected slice changed', () => {
    resetAll()
    timelineActions.loadMedia(video)
    const renders = { curtain: 0, frame: 0, paint: 0, trim: 0, job: 0, workflow: 0, theme: 0 }
    const probe = (key: keyof typeof renders, hook: () => unknown) => () => {
      hook()
      renders[key] += 1
      return null
    }
    const probes = {
      curtain: probe('curtain', () => useStageStore((s) => s.splitCurtainX)),
      frame: probe('frame', () => useTimelineStore((s) => s.currentFrame)),
      paint: probe('paint', () => useStageStore((s) => s.paintActive)),
      // A fresh object per call must not loop or re-render while its fields are unchanged.
      trim: probe('trim', () => useTimelineStore((s) => ({ a: s.trimInFrame, b: s.trimOutFrame }), shallowEqual)),
      job: probe('job', () => useTelemetryStore((s) => s.jobState)),
      workflow: probe('workflow', () => useQueueStore((s) => s.workflowMode)),
      theme: probe('theme', () => useThemeStore((s) => s.theme)),
    }
    const root = createRoot(container())
    act(() => root.render(createElement(
      Fragment,
      null,
      ...Object.values(probes).map((Component, index) => createElement(Component, { key: index })),
    )))
    assert.deepEqual(renders, { curtain: 1, frame: 1, paint: 1, trim: 1, job: 1, workflow: 1, theme: 1 })

    for (let step = 1; step <= 60; step += 1) {
      act(() => {
        stageActions.setSplitCurtain(step / 100)
        timelineActions.seekFrame(step)
      })
    }
    assert.deepEqual(renders, { curtain: 61, frame: 61, paint: 1, trim: 1, job: 1, workflow: 1, theme: 1 })

    act(() => {
      stageActions.moveLoupe(0.25, 0.75)
      telemetryActions.applyTelemetryFrame({
        fps_current: 31, fps_avg: 30, vram_used_mb: 4000, vram_total_mb: 12000, stage_name: 'restore',
        stage_pct: 10, overall_pct: 5, eta_sec: 90, skipped_frames: 0, reconstructed_frames: 3,
        bottleneck_stage: null, worker_pid: 42,
      })
    })
    assert.deepEqual(renders, { curtain: 61, frame: 61, paint: 1, trim: 1, job: 1, workflow: 1, theme: 1 })

    act(() => timelineActions.setTrimIn(10))
    act(() => telemetryActions.setJobState('RECONSTRUCTING'))
    assert.deepEqual(renders, { curtain: 61, frame: 61, paint: 1, trim: 2, job: 2, workflow: 1, theme: 1 })
    act(() => root.unmount())
  })
})

describe('stage actions', () => {
  beforeEach(resetAll)

  it('deduplicates the media bin by path and selects a neighbour on removal', () => {
    stageActions.addMedia([video, { ...video, id: 'dup', path: 'f:/videos/CLIP.mp4' }, image])
    assert.deepEqual(stageStore.getState().mediaBin.map((item) => item.id), ['clip', 'photo'])
    stageActions.removeMedia('clip')
    assert.equal(stageStore.getState().activeMedia?.id, 'photo')
    stageActions.clearMedia()
    assert.equal(stageStore.getState().activeMedia, null)
    assert.deepEqual(stageStore.getState().mediaBin, INITIAL_STAGE_STATE.mediaBin)
  })

  it('keeps the image point under the cursor fixed while zooming', () => {
    const cursor = { x: 120, y: -40 }
    const pointUnderCursor = () => {
      const { zoom, panX, panY } = stageStore.getState()
      return [(cursor.x - panX) / zoom, (cursor.y - panY) / zoom]
    }
    stageActions.setZoomPreset(1)
    stageActions.panBy(15, 25)
    const beforeZoom = pointUnderCursor()
    stageActions.zoomAtCursor(1.7, cursor.x, cursor.y)
    const afterZoom = pointUnderCursor()
    assert.ok(Math.abs(beforeZoom[0]! - afterZoom[0]!) < 1e-9)
    assert.ok(Math.abs(beforeZoom[1]! - afterZoom[1]!) < 1e-9)
    assert.equal(stageStore.getState().zoomPreset, 2)
    stageActions.zoomAtCursor(1000, 0, 0)
    assert.equal(stageStore.getState().zoom, MAX_ZOOM)

    stageActions.resetView()
    stageActions.zoomAtCursor(2, 0, 0, 0.4)
    assert.equal(stageStore.getState().zoom, 0.8, 'leaving fit starts from the effective on-screen scale')
  })

  it('clamps curtain, loupe and brush controls', () => {
    stageActions.setSplitCurtain(4)
    stageActions.moveLoupe(-1, Number.NaN)
    stageActions.setLoupeZoom(100)
    stageActions.setBrushRadius(1)
    const { splitCurtainX, loupeX, loupeY, loupeZoom, brushRadiusPx } = stageStore.getState()
    assert.deepEqual([splitCurtainX, loupeX, loupeY, loupeZoom, brushRadiusPx], [1, 0, 0, 12, 2])
  })

  it('records normalized brush strokes with undo and redo', () => {
    stageActions.setPropagateMode('bbox_track')
    stageActions.beginStroke(12, [0.1, 1.4])
    stageActions.extendStroke([0.2, 0.3])
    stageActions.extendStroke([0.2, 0.3])
    stageActions.endStroke()
    stageActions.extendStroke([0.9, 0.9])
    const [stroke] = stageStore.getState().manualStrokes
    assert.deepEqual(stroke?.points, [[0.1, 1], [0.2, 0.3]])
    assert.equal(stroke?.frame_index, 12)
    assert.equal(stroke?.propagate_mode, 'bbox_track')
    stageActions.undoStroke()
    assert.equal(stageStore.getState().manualStrokes.length, 0)
    stageActions.redoStroke()
    assert.equal(stageStore.getState().manualStrokes.length, 1)
    stageActions.clearStrokes()
    stageActions.redoStroke()
    assert.equal(stageStore.getState().manualStrokes.length, 0)
  })

  it('mirrors Snapshot A/B from the compare-runs manager until unbound', () => {
    const manager = createCompareRunsManager()
    const unbind = stageActions.bindCompareRuns(manager)
    const input = {
      mediaPath: video.path, frameIndex: 1, tier: 1 as const, modelId: 'kiyo-v4', strength: 1,
      coverageMode: 'auto_spans' as const, gpuRung: null, elapsedMs: 100, imageUrl: 'data:,', width: 2, height: 2,
    }
    const a = manager.pinSnapshot(input, 'A')
    const b = manager.pinSnapshot({ ...input, modelId: 'kiyo-ltx-v1.2', tier: 2 }, 'B')
    assert.equal(stageStore.getState().pinnedSnapshotA?.runId, a.runId)
    assert.equal(stageStore.getState().pinnedSnapshotB?.runId, b.runId)
    assert.equal(stageStore.getState().compareMode, manager.getState().mode)
    unbind()
    manager.clear()
    assert.equal(stageStore.getState().pinnedSnapshotA?.runId, a.runId)
    manager.dispose()
  })
})

describe('timeline actions', () => {
  beforeEach(resetAll)

  it('clamps frame, time and trim handles to the loaded source', () => {
    timelineActions.loadMedia(video)
    timelineActions.seekFrame(999)
    assert.equal(timelineStore.getState().currentFrame, 299)
    timelineActions.seekTime(1.0)
    assert.equal(timelineStore.getState().currentFrame, 30)
    timelineActions.seekTime(-3)
    assert.equal(timelineStore.getState().currentTimeSeconds, 0)
    timelineActions.stepFrames(-1)
    assert.equal(timelineStore.getState().currentFrame, 0)
    timelineActions.setTrimOut(100)
    timelineActions.setTrimIn(250)
    assert.deepEqual([timelineStore.getState().trimInFrame, timelineStore.getState().trimOutFrame], [100, 100])
    timelineActions.resetTrim()
    assert.deepEqual([timelineStore.getState().trimInFrame, timelineStore.getState().trimOutFrame], [0, 299])
  })

  it('toggles span inclusion and jumps to a selected span', () => {
    timelineActions.loadMedia(video)
    const span = { spanId: 's1', startFrame: 40, endFrame: 80, kind: 'mosaic' as const, confidence: 0.3, included: true }
    timelineActions.setSpans([span])
    timelineActions.selectSpan('s1')
    assert.equal(timelineStore.getState().currentFrame, 40)
    timelineActions.toggleSpan('s1')
    assert.equal(timelineStore.getState().spans[0]?.included, false)
    timelineActions.setSpans([])
    assert.equal(timelineStore.getState().selectedSpanId, null)
  })

  it('treats a still image as a single frame', () => {
    timelineActions.loadMedia(image)
    timelineActions.seekFrame(5)
    const state = timelineStore.getState()
    assert.deepEqual([state.totalFrames, state.currentFrame, state.durationSeconds], [1, 0, 0])
  })
})

const preflight: GpuPreflightStatus = {
  active_rung: 'RUNG_3_PYTORCH_CUDA_FP16', preferred_rung: 'RUNG_1_TENSORRT_RTX', cuda_available: true,
  diagnostic_cpu_fallback_allowed: false, diagnostic_cpu_active: false, device_name: 'RTX 4070',
  driver_version: '600.1', vram_total_mb: 12282, vram_free_mb: 900, vram_tier: 'TIER_12GB_RTX4070',
  wddm_mode: 'WDDM', trt_rtx_available: false, ort_cuda_available: true, pynv_codec_available: true,
  degraded_reason: 'TensorRT-RTX is not installed.',
}

describe('telemetry actions', () => {
  beforeEach(resetAll)

  it('syncs the GPU rung and derives plain-English problems', () => {
    telemetryActions.addProblem({
      id: 'codec', severity: 'info', stage: 'probe', title: 'Codec', detail: 'd', remedy: 'r',
    })
    telemetryActions.setGpuPreflight(preflight)
    const state = telemetryStore.getState()
    assert.equal(state.activeRung, 'RUNG_3_PYTORCH_CUDA_FP16')
    assert.equal(state.vramTier, 'TIER_12GB_RTX4070')
    assert.deepEqual(state.problems.map((p) => p.id), ['codec', 'derived:rung-degraded', 'derived:vram-low'])
    telemetryActions.setGpuPreflight(null)
    assert.deepEqual(telemetryStore.getState().problems.map((p) => p.id), ['codec'])
    telemetryActions.dismissProblem('codec')
    assert.deepEqual(telemetryStore.getState().problems, [])
  })

  it('flags diagnostic CPU, missing CUDA, failed jobs and weak spans', () => {
    const cpu = deriveProblems({
      gpuPreflight: { ...preflight, diagnostic_cpu_active: true, vram_free_mb: null }, jobState: 'IDLE',
    })
    assert.equal(cpu[0]?.severity, 'warning')
    const missing = deriveProblems({
      gpuPreflight: { ...preflight, cuda_available: false, vram_free_mb: null }, jobState: 'FAILED',
      spans: [{ spanId: 'x', startFrame: 7, endFrame: 9, kind: 'blur', confidence: 0.2, included: true }],
    })
    assert.deepEqual(missing.map((p) => p.severity), ['error', 'error', 'info'])
    assert.equal(missing[2]?.frameIndex, 7)
  })

  it('treats both queue work and Instant Frame as inference', () => {
    telemetryActions.setPreviewInferring(true)
    assert.equal(telemetryStore.getState().isInferring, true)
    telemetryActions.setJobState('DONE')
    assert.equal(telemetryStore.getState().isInferring, true)
    telemetryActions.setPreviewInferring(false)
    assert.equal(telemetryStore.getState().isInferring, false)
    telemetryActions.setJobState('UPSCALING')
    assert.equal(telemetryStore.getState().isInferring, true)
  })

  it('projects v2 item states onto the canonical job state', () => {
    const batch = (...states: string[]) => [{
      batch_id: 'b', state: 'queued', accepted_count: states.length, rejected_count: 0,
      items: states.map((state, index) => ({ input: `i${index}`, job_id: `j${index}`, state: state as never, error: null })),
    }]
    assert.equal(canonicalJobStateFromBatches(batch('queued', 'restoring')), 'RECONSTRUCTING')
    assert.equal(canonicalJobStateFromBatches(batch('completed', 'stopping')), 'STOPPING')
    assert.equal(canonicalJobStateFromBatches(batch('completed', 'queued')), 'QUEUED')
    assert.equal(canonicalJobStateFromBatches(batch('completed', 'failed')), 'FAILED')
    assert.equal(canonicalJobStateFromBatches(batch('completed')), 'DONE')
    assert.equal(canonicalJobStateFromBatches([]), 'IDLE')
  })
})

describe('theme actions', () => {
  function memory(initial?: string) {
    const values = new Map<string, string>(initial === undefined ? [] : [[THEME_STORAGE_KEY, initial]])
    return {
      values,
      getItem: (key: string) => values.get(key) ?? null,
      setItem: (key: string, value: string) => void values.set(key, value),
    }
  }

  it('persists the five themes and clamped panel sizes without overlay flags', () => {
    const storage = memory()
    for (const theme of ['prism-caustics', 'anamorphic-bokeh', 'pixel-dissolve-lattice', 'frosted-silica', 'reference-obsidian'] as const) {
      themeActions.setTheme(theme)
      saveThemeWorkspace(storage)
      assert.equal(loadThemeWorkspace(storage).theme, theme)
    }
    themeActions.setTheme('nope' as never)
    assert.equal(themeStore.getState().theme, 'reference-obsidian')
    themeActions.setPanelSize('rightDeckWidthPx', 9999)
    themeActions.setModelHubOpen(true)
    saveThemeWorkspace(storage)
    assert.equal(loadThemeWorkspace(storage).rightDeckWidthPx, 560)
    assert.equal(loadThemeWorkspace(storage).modelHubOpen, false)
    themeActions.reset()
  })

  it('falls back to defaults for corrupt or hostile storage', () => {
    assert.equal(loadThemeWorkspace(memory('{not json')).theme, 'reference-obsidian')
    const loaded = loadThemeWorkspace(memory('{"theme":"x","leftBinWidthPx":"wide","bottomDrawerHeightPx":1}'))
    assert.deepEqual([loaded.theme, loaded.leftBinWidthPx, loaded.bottomDrawerHeightPx], ['reference-obsidian', 256, 160])
    assert.equal(loadThemeWorkspace(null).leftBinOpen, true)
  })
})
