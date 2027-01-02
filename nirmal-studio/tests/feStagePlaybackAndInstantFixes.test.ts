import assert from 'node:assert/strict'
import { act, createElement } from 'react'
import { createRoot } from 'react-dom/client'
import { after, afterEach, before, beforeEach, describe, it } from 'node:test'

import type { MediaBinItem } from '../src/contracts/opticalStudioContract.ts'
import {
  INITIAL_QUEUE_STATE,
  queueStore,
} from '../src/stores/queueStore.ts'
import {
  INITIAL_STAGE_STATE,
  pruneBlobUrls,
  stageActions,
  stageStore,
  trackBlobUrl,
} from '../src/stores/stageStore.ts'
import {
  INITIAL_TIMELINE_STATE,
  nextPlaybackRate,
  normalizePlaybackRate,
  timelineActions,
  timelineStore,
} from '../src/stores/timelineStore.ts'
import { stageNoticeStore } from '../src/stage/diagnostics.ts'
import { collectDiagnostics } from '../src/stage/diagnostics.ts'
import {
  applyTransportAction,
  resolveTransportShortcut,
  setTrimAtPlayhead,
  shuttleFaster,
  shuttleSlower,
  togglePlay,
  type TransportKeyInput,
} from '../src/stage/transport.ts'
import {
  frameAtTime,
  resolveFrameBound,
  shouldPauseAtTrimOut,
  useVideoSync,
} from '../src/stage/useVideoSync.ts'
import {
  exceedsDragThreshold,
  loupeMagnification,
  normalizeWheelDeltaY,
} from '../src/stage/viewport.ts'
import {
  commitStroke,
  clearStrokes,
  nearestMagnet,
  sameBox,
} from '../src/stage/paintStrokes.ts'
import {
  createSerialRunner,
  toSpanEntries,
  toSpanKind,
} from '../src/stage/useSpanManifest.ts'
import { buildInstantFrameRequest } from '../src/stage/useInstantFrameBridge.ts'
import {
  InstantFrameSessionClient,
  uploadBrowserMediaToCore,
  type InstantFrameSocketLike,
} from '../src/lib/previewClient.ts'
import type { CoreConnection } from '../src/lib/coreClient.ts'

const CONNECTED: CoreConnection = {
  connected: true,
  port: 43150,
  sessionToken: 'fe-stage-session-token-1',
  statusMessage: 'connected',
}

const videoItem = (overrides: Partial<MediaBinItem> = {}): MediaBinItem => ({
  id: 'clip-fe',
  path: 'F:\\Videos\\clip-fe.mp4',
  name: 'clip-fe.mp4',
  mediaKind: 'video',
  width: 1280,
  height: 720,
  fps: 24,
  frameCount: 240,
  durationSeconds: 10,
  codec: 'MP4',
  thumbnailUrl: null,
  sizeBytes: 1000,
  ...overrides,
})

/** Fake <video>: records every write so the tests can assert exactly what the hook asked for. */
class FakeVideo {
  readyState = 0
  seeking = false
  duration = Number.NaN
  muted = false
  volume = 1
  playbackRate = 1
  paused = true
  playCalls = 0
  pauseCalls = 0
  currentTimeWrites: number[] = []
  playImpl: () => Promise<void> = () => Promise.resolve()
  private time = 0
  private readonly listeners = new Map<string, Set<() => void>>()

  get currentTime(): number {
    return this.time
  }

  set currentTime(value: number) {
    this.time = value
    this.currentTimeWrites.push(value)
  }

  play(): Promise<void> {
    this.playCalls += 1
    this.paused = false
    return this.playImpl()
  }

  pause(): void {
    this.pauseCalls += 1
    this.paused = true
  }

  addEventListener(type: string, listener: () => void): void {
    const set = this.listeners.get(type) ?? new Set<() => void>()
    set.add(listener)
    this.listeners.set(type, set)
  }

  removeEventListener(type: string, listener: () => void): void {
    this.listeners.get(type)?.delete(listener)
  }

  dispatch(type: string): void {
    for (const listener of Array.from(this.listeners.get(type) ?? [])) listener()
  }

  /** Moves the playhead the way a decoder would while playing. */
  setTime(seconds: number): void {
    this.time = seconds
  }
}

const wait = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms))

function resetStores(): void {
  stageActions.reset()
  timelineActions.reset()
  queueStore.setState(INITIAL_QUEUE_STATE)
  stageNoticeStore.setState({ previewError: null, transcodeNotice: null, mediaError: null, previewHint: null })
}

describe('useVideoSync pure frame math', () => {
  it('prefers the probed frame count and derives the bound from duration only when it is unknown', () => {
    assert.equal(resolveFrameBound(240, 10, 24), 240)
    assert.equal(resolveFrameBound(0, 2, 24), 48)
    assert.equal(resolveFrameBound(0, Number.NaN, 24), null)
    assert.equal(resolveFrameBound(0, 0, 24), null)
  })

  it('clamps frames to the bound when one is known and floors raw time otherwise', () => {
    assert.equal(frameAtTime(1.0, 24, 48), 24)
    assert.equal(frameAtTime(99, 24, 48), 47)
    assert.equal(frameAtTime(1.0, 24, null), 24)
    assert.equal(frameAtTime(-0.5, 24, 48), 0)
  })

  it('pauses at the trim out point only after the whole out frame has played, and never for an empty range', () => {
    assert.equal(shouldPauseAtTrimOut(10.9, 0, 10), false)
    assert.equal(shouldPauseAtTrimOut(11, 0, 10), true)
    assert.equal(shouldPauseAtTrimOut(50, 5, 5), false)
  })
})

describe('useVideoSync against a fake <video> (real reconciler)', () => {
  const globals = globalThis as Record<string, unknown>
  let previousWindow: unknown
  let previousRaf: unknown
  let previousCaf: unknown
  const timers = new Map<number, ReturnType<typeof setTimeout>>()
  let timerSeq = 0

  before(() => {
    previousWindow = globals.window
    previousRaf = globals.requestAnimationFrame
    previousCaf = globals.cancelAnimationFrame
    globals.IS_REACT_ACT_ENVIRONMENT = true
    globals.window = { event: undefined, HTMLIFrameElement: class {} }
    // Node has no frame clock. A 4 ms timer stands in for one display frame.
    globals.requestAnimationFrame = (callback: (time: number) => void) => {
      timerSeq += 1
      const id = timerSeq
      timers.set(id, setTimeout(() => { timers.delete(id); callback(0) }, 4))
      return id
    }
    globals.cancelAnimationFrame = (id: number) => {
      clearTimeout(timers.get(id))
      timers.delete(id)
    }
  })

  after(() => {
    globals.window = previousWindow
    globals.requestAnimationFrame = previousRaf
    globals.cancelAnimationFrame = previousCaf
    globals.IS_REACT_ACT_ENVIRONMENT = false
  })

  beforeEach(resetStores)
  afterEach(() => {
    for (const handle of timers.values()) clearTimeout(handle)
    timers.clear()
  })

  function container(): Element {
    const document = { nodeType: 9, addEventListener() {}, removeEventListener() {} }
    return {
      nodeType: 1, nodeName: 'DIV', tagName: 'DIV', ownerDocument: document, textContent: '',
      addEventListener() {}, removeEventListener() {},
    } as unknown as Element
  }

  function mount(video: FakeVideo): () => void {
    function Probe() {
      useVideoSync(video as unknown as HTMLVideoElement)
      return null
    }
    const root = createRoot(container())
    act(() => root.render(createElement(Probe)))
    return () => act(() => root.unmount())
  }

  it('defers a seek that arrives before the element can take it, then lands it on loadedmetadata', () => {
    timelineActions.loadMedia(videoItem())
    const video = new FakeVideo()
    const unmount = mount(video)
    timelineActions.seekFrame(48)
    // Not ready: nothing is written to the element, and the request is not dropped.
    assert.deepEqual(video.currentTimeWrites, [])
    video.readyState = 1
    video.dispatch('loadedmetadata')
    assert.equal(video.currentTime, (48 + 0.5) / 24)
    unmount()
  })

  it('pauses at the trim out point and never advances past it', async () => {
    timelineActions.loadMedia(videoItem())
    timelineActions.setTrimOut(10)
    const video = new FakeVideo()
    video.readyState = 4
    const unmount = mount(video)
    timelineActions.setPlaying(true)
    video.setTime(11.3 / 24)
    await wait(40)
    const state = timelineStore.getState()
    assert.equal(state.isPlaying, false)
    assert.equal(state.currentFrame, 10)
    unmount()
  })

  it('keeps counting frames past the probed count when the element reports a duration instead', async () => {
    timelineActions.loadMedia(videoItem({ frameCount: 0, durationSeconds: null }))
    const video = new FakeVideo()
    video.readyState = 4
    video.duration = 2
    const unmount = mount(video)
    timelineActions.setPlaying(true)
    video.setTime(1.0)
    await wait(40)
    assert.equal(timelineStore.getState().currentFrame, 24)
    assert.equal(timelineStore.getState().isPlaying, true)
    timelineActions.setPlaying(false)
    unmount()
  })

  it('writes the final frame on ended instead of leaving the playhead one frame short', () => {
    timelineActions.loadMedia(videoItem())
    const video = new FakeVideo()
    video.readyState = 4
    video.duration = 10
    const unmount = mount(video)
    timelineActions.setPlaying(true)
    video.dispatch('ended')
    const state = timelineStore.getState()
    assert.equal(state.currentFrame, 239)
    assert.equal(state.isPlaying, false)
    unmount()
  })

  it('ignores a superseded play request so a fast pause cannot desync isPlaying or report an error', async () => {
    timelineActions.loadMedia(videoItem())
    const video = new FakeVideo()
    video.readyState = 4
    const firstPlay: { reject?: (reason: unknown) => void } = {}
    video.playImpl = () => new Promise<void>((_resolve, reject) => { firstPlay.reject = reject })
    const unmount = mount(video)
    timelineActions.setPlaying(true)
    timelineActions.setPlaying(false)
    firstPlay.reject?.(Object.assign(new Error('The play() request was interrupted'), { name: 'AbortError' }))
    await wait(5)
    assert.equal(timelineStore.getState().isPlaying, false)
    assert.equal(stageNoticeStore.getState().mediaError, null)
    unmount()
  })

  it('reports a genuine decode rejection to the stage notices and stops playback', async () => {
    timelineActions.loadMedia(videoItem())
    const video = new FakeVideo()
    video.readyState = 4
    video.playImpl = () => Promise.reject(Object.assign(new Error('codec unsupported'), { name: 'NotSupportedError' }))
    const unmount = mount(video)
    timelineActions.setPlaying(true)
    await wait(5)
    assert.equal(timelineStore.getState().isPlaying, false)
    assert.equal(stageNoticeStore.getState().mediaError, 'Playback failed: codec unsupported')
    unmount()
  })

  it('applies mute, volume and shuttle speed from the timeline to the element', () => {
    timelineActions.loadMedia(videoItem())
    const video = new FakeVideo()
    video.readyState = 4
    const unmount = mount(video)
    timelineActions.setMuted(true)
    timelineActions.setVolume(0.4)
    timelineActions.setPlaybackRate(1.5)
    assert.equal(video.muted, true)
    assert.equal(video.volume, 0.4)
    assert.equal(video.playbackRate, 1.5)
    unmount()
  })
})

describe('transport keyboard shortcuts', () => {
  const key = (overrides: Partial<TransportKeyInput>): TransportKeyInput => ({
    key: '',
    shift: false,
    ctrlOrMeta: false,
    alt: false,
    repeat: false,
    editable: false,
    onButton: false,
    spaceHeld: false,
    ...overrides,
  })

  it('maps Space and K to play/pause, J and L to shuttle, and I and O to trim, case-insensitively', () => {
    assert.deepEqual(resolveTransportShortcut(key({ key: ' ' })), { kind: 'playPause' })
    assert.deepEqual(resolveTransportShortcut(key({ key: 'K' })), { kind: 'playPause' })
    assert.deepEqual(resolveTransportShortcut(key({ key: 'j' })), { kind: 'slower' })
    assert.deepEqual(resolveTransportShortcut(key({ key: 'L' })), { kind: 'faster' })
    assert.deepEqual(resolveTransportShortcut(key({ key: 'I' })), { kind: 'trim', edge: 'in' })
    assert.deepEqual(resolveTransportShortcut(key({ key: 'o' })), { kind: 'trim', edge: 'out' })
  })

  it('steps one frame, or ten with Shift, and jumps to the trim bounds with Home and End', () => {
    assert.deepEqual(resolveTransportShortcut(key({ key: 'ArrowLeft' })), { kind: 'step', frames: -1 })
    assert.deepEqual(resolveTransportShortcut(key({ key: 'ArrowRight', shift: true })), { kind: 'step', frames: 10 })
    assert.deepEqual(resolveTransportShortcut(key({ key: 'Home' })), { kind: 'jumpIn' })
    assert.deepEqual(resolveTransportShortcut(key({ key: 'End' })), { kind: 'jumpOut' })
  })

  it('leaves text fields, browser shortcuts, held Space-to-pan, and repeated or button Space alone', () => {
    assert.equal(resolveTransportShortcut(key({ key: 'k', editable: true })), null)
    assert.equal(resolveTransportShortcut(key({ key: 'k', ctrlOrMeta: true })), null)
    assert.equal(resolveTransportShortcut(key({ key: 'ArrowLeft', alt: true })), null)
    assert.equal(resolveTransportShortcut(key({ key: ' ', repeat: true })), null)
    assert.equal(resolveTransportShortcut(key({ key: ' ', onButton: true })), null)
    assert.equal(resolveTransportShortcut(key({ key: ' ', spaceHeld: true })), null)
    assert.equal(resolveTransportShortcut(key({ key: 'x' })), null)
  })
})

describe('transport commands and shuttle speed', () => {
  beforeEach(resetStores)

  it('steps the shuttle up to 2x and down to 0.5x while playing, and starts at 1x from a stop', () => {
    timelineActions.loadMedia(videoItem())
    shuttleFaster()
    assert.deepEqual([timelineStore.getState().isPlaying, timelineStore.getState().playbackRate], [true, 1])
    shuttleFaster()
    assert.equal(timelineStore.getState().playbackRate, 1.5)
    shuttleFaster()
    shuttleFaster()
    assert.equal(timelineStore.getState().playbackRate, 2)
    shuttleSlower()
    shuttleSlower()
    shuttleSlower()
    shuttleSlower()
    assert.equal(timelineStore.getState().playbackRate, 0.5)
  })

  it('steps back one frame with J while paused', () => {
    timelineActions.loadMedia(videoItem())
    timelineActions.seekFrame(5)
    applyTransportAction({ kind: 'slower' })
    assert.equal(timelineStore.getState().currentFrame, 4)
    assert.equal(timelineStore.getState().isPlaying, false)
  })

  it('starts inside the trim range when play is pressed past the out point', () => {
    timelineActions.loadMedia(videoItem())
    timelineStore.setState({ trimInFrame: 10, trimOutFrame: 20 })
    timelineActions.seekFrame(30)
    togglePlay()
    assert.equal(timelineStore.getState().currentFrame, 10)
    assert.equal(timelineStore.getState().isPlaying, true)
  })

  it('keeps the in point before the out point when trim is set at the playhead', () => {
    timelineActions.loadMedia(videoItem())
    timelineStore.setState({ trimInFrame: 0, trimOutFrame: 40 })
    timelineActions.seekFrame(90)
    setTrimAtPlayhead('in')
    assert.equal(timelineStore.getState().trimInFrame, 40)
    timelineActions.seekFrame(10)
    setTrimAtPlayhead('out')
    assert.equal(timelineStore.getState().trimOutFrame, 40)
  })
})

describe('timeline store media duration and playback preferences', () => {
  beforeEach(resetStores)

  it('adopts the real duration as the frame count only when no frame count is known', () => {
    timelineActions.loadMedia(videoItem({ frameCount: 0, durationSeconds: null }))
    timelineActions.applyMediaDuration(2.5)
    assert.equal(timelineStore.getState().totalFrames, 60)
    assert.equal(timelineStore.getState().trimOutFrame, 59)
    assert.equal(timelineStore.getState().durationSeconds, 2.5)

    timelineActions.loadMedia(videoItem({ frameCount: 240 }))
    timelineActions.applyMediaDuration(9)
    assert.equal(timelineStore.getState().totalFrames, 240)
    assert.equal(timelineStore.getState().durationSeconds, 9)
  })

  it('clamps playback rate to the supported speeds and volume to [0, 1]', () => {
    assert.equal(normalizePlaybackRate(1.2), 1)
    assert.equal(normalizePlaybackRate(0.1), 0.5)
    assert.equal(normalizePlaybackRate(Number.NaN), 1)
    assert.equal(nextPlaybackRate(2, 1), 2)
    assert.equal(nextPlaybackRate(0.5, -1), 0.5)
    timelineActions.setVolume(2)
    assert.equal(timelineStore.getState().volume, 1)
    timelineActions.setVolume(-1)
    assert.equal(timelineStore.getState().volume, 0)
  })

  it('keeps mute and speed across a media change', () => {
    timelineActions.setMuted(true)
    timelineActions.setPlaybackRate(1.5)
    timelineActions.loadMedia(videoItem())
    assert.equal(timelineStore.getState().muted, true)
    assert.equal(timelineStore.getState().playbackRate, 1.5)
    assert.equal(INITIAL_TIMELINE_STATE.volume, 1)
  })
})

describe('stage store media patching and blob URL lifetime', () => {
  beforeEach(resetStores)

  it('patches one bin item and the active item together, and ignores unknown ids', () => {
    const item = videoItem({ id: 'patch-me', path: 'blob:patch-me', thumbnailUrl: 'blob:patch-me' })
    stageActions.addMedia(item)
    stageActions.selectMedia('patch-me')
    const patched = stageActions.patchMedia('patch-me', { path: 'F:\\staged\\clip.mp4' })
    assert.equal(patched?.path, 'F:\\staged\\clip.mp4')
    assert.equal(stageStore.getState().activeMedia?.path, 'F:\\staged\\clip.mp4')
    assert.equal(stageStore.getState().mediaBin[0]?.thumbnailUrl, 'blob:patch-me')
    assert.equal(stageActions.patchMedia('missing', { path: 'x' }), null)
  })

  it('revokes only tracked blob URLs that no bin item still references', () => {
    const revoked: string[] = []
    const original = URL.revokeObjectURL
    URL.revokeObjectURL = (url: string) => { revoked.push(url) }
    try {
      trackBlobUrl('blob:kept-by-bin')
      trackBlobUrl('blob:orphan')
      trackBlobUrl('F:\\not-a-blob.mp4')
      stageActions.addMedia(videoItem({ id: 'kept', path: 'blob:kept-by-bin' }))
      pruneBlobUrls()
      assert.deepEqual(revoked, ['blob:orphan'])
    } finally {
      URL.revokeObjectURL = original
    }
  })
})

describe('viewport helpers', () => {
  it('lets a 2x Loupe magnify 2x relative to the displayed image at Fit, not 8x', () => {
    const fitZoom = 0.25
    const magnification = loupeMagnification(fitZoom, 2)
    assert.equal(magnification / fitZoom, 2)
    assert.ok(loupeMagnification(0, 2) > 0, 'a zero view zoom must not produce a zero or infinite patch')
  })

  it('normalizes line and page wheel deltas to pixels and leaves pixel deltas alone', () => {
    assert.equal(normalizeWheelDeltaY(3, 1, 800), 48)
    assert.equal(normalizeWheelDeltaY(1, 2, 500), 500)
    assert.equal(normalizeWheelDeltaY(10, 0, 800), 10)
    assert.equal(normalizeWheelDeltaY(Number.NaN, 0, 800), 0)
  })

  it('requires more than 4 px of travel before a drag counts', () => {
    assert.equal(exceedsDragThreshold(3, 0), false)
    assert.equal(exceedsDragThreshold(4, 0), false)
    assert.equal(exceedsDragThreshold(3, 3), true)
  })
})

describe('paint strokes and crop changes', () => {
  beforeEach(() => {
    resetStores()
    stageStore.setState({ activeMedia: videoItem() })
    queueStore.setState({ coverageMode: 'auto_spans' })
  })

  it('snaps to the nearest reachable edge regardless of edge order, and leaves distant values alone', () => {
    assert.equal(nearestMagnet(41, [0, 52, 100], 10, 100), 42)
    assert.equal(nearestMagnet(41, [100, 52, 0], 10, 100), 42)
    assert.equal(nearestMagnet(60, [0, 52, 100], 10, 100), 62)
    assert.equal(nearestMagnet(50, [0, 52, 100], 10, 100), 50)
  })

  it('treats identical boxes as unchanged', () => {
    assert.equal(sameBox([0.1, 0.2, 0.5, 0.6], [0.1, 0.2, 0.5, 0.6]), true)
    assert.equal(sameBox([0.1, 0.2, 0.5, 0.6], [0.1, 0.2, 0.5, 0.61]), false)
  })

  it('does not restore a coverage mode the user picked after painting', () => {
    commitStroke([[0.1, 0.1]])
    assert.equal(queueStore.getState().coverageMode, 'manual_brush')
    queueStore.setState({ coverageMode: 'full_frame' })
    clearStrokes()
    assert.equal(queueStore.getState().coverageMode, 'full_frame')
  })

  it('restores the coverage mode that painting replaced when the user has not chosen another', () => {
    commitStroke([[0.1, 0.1]])
    clearStrokes()
    assert.equal(queueStore.getState().coverageMode, 'auto_spans')
  })
})

describe('span manifest mapping and write ordering', () => {
  it('keeps UI span kinds and maps core-only kinds to mosaic shading', () => {
    assert.equal(toSpanKind('blur'), 'blur')
    assert.equal(toSpanKind('face_mosaic'), 'face_mosaic')
    assert.equal(toSpanKind('mosaic_ltx'), 'mosaic')
  })

  it('maps manifest spans to timeline entries, dropping clean passthrough and keeping review badges', () => {
    const entries = toSpanEntries({
      jobId: 'job-1',
      revision: 3,
      thumbnailUrl: null,
      sizeBytes: null,
      spans: [
        { spanId: 'a', revision: 1, startFrame: 4, endFrame: 9, kind: 'blur', state: 'flagged', shotId: null, confidence: null, manualRois: [], enabled: true },
        { spanId: 'b', revision: 1, startFrame: 10, endFrame: 12, kind: 'clean_passthrough', state: 'disabled', shotId: null, confidence: 0.9, manualRois: [], enabled: false },
      ],
    } as never)
    assert.equal(entries.length, 1)
    assert.deepEqual(entries[0], {
      spanId: 'a', startFrame: 4, endFrame: 9, kind: 'blur', confidence: 1, included: true, reviewBadge: 'Needs review',
    })
  })

  it('runs queued span writes strictly in submission order, one at a time', async () => {
    const run = createSerialRunner()
    const log: string[] = []
    const first = run(async () => {
      log.push('first:start')
      await wait(15)
      log.push('first:end')
      return 1
    })
    const second = run(async () => {
      log.push('second:start')
      return 2
    })
    assert.deepEqual(await Promise.all([first, second]), [1, 2])
    assert.deepEqual(log, ['first:start', 'first:end', 'second:start'])
  })
})

describe('diagnostics for the stage', () => {
  const telemetry = {
    problems: [],
    gpuPreflight: null,
    activeRung: null,
    allowDiagnosticCpuFallback: false,
    telemetryFrame: null,
  } as never
  const notices = { previewError: null, transcodeNotice: null, mediaError: null, previewHint: null }

  it('does not flag an excluded span, but still flags an included low-confidence one', () => {
    const spans = [
      { spanId: 'excluded', startFrame: 0, endFrame: 5, kind: 'mosaic' as const, confidence: 0.1, included: false },
      { spanId: 'weak', startFrame: 6, endFrame: 9, kind: 'mosaic' as const, confidence: 0.2, included: true },
    ]
    const ids = collectDiagnostics(telemetry, spans, notices, []).map((item) => item.id)
    assert.equal(ids.includes('span-excluded'), false)
    assert.equal(ids.includes('span-weak'), true)
  })

  it('titles only explicit memory step-downs as a VRAM tile change', () => {
    const oom = collectDiagnostics({
      ...(telemetry as object),
      gpuPreflight: { cuda_available: true, pynv_codec_available: true, degraded_reason: 'Tile size was stepped down to fit VRAM', diagnostic_cpu_active: false },
    } as never, [], notices, [])
    assert.equal(oom.find((item) => item.id === 'gpu-degraded')?.title, 'Tile size was stepped down to fit VRAM')

    const generic = collectDiagnostics({
      ...(telemetry as object),
      gpuPreflight: { cuda_available: true, pynv_codec_available: true, degraded_reason: 'Mobile tiles rendered slowly', diagnostic_cpu_active: false },
    } as never, [], notices, [])
    assert.equal(generic.find((item) => item.id === 'gpu-degraded')?.title, 'GPU acceleration is degraded')
  })
})

describe('Instant Frame request builder', () => {
  beforeEach(() => {
    resetStores()
    stageStore.setState({ activeMedia: videoItem() })
  })

  it('returns nothing without media, or for convert/subtitle work with both switched off', () => {
    stageStore.setState({ activeMedia: null })
    assert.equal(buildInstantFrameRequest('demosaic', [1]), null)
    stageStore.setState({ activeMedia: videoItem() })
    queueStore.setState({ convertEnabled: false, subtitlesEnabled: false })
    assert.equal(buildInstantFrameRequest('convert_subtitles', [1]), null)
  })

  it('renders a convert preview when conversion is on, and a subtitle preview when only subtitles are', () => {
    queueStore.setState({ convertEnabled: true, subtitlesEnabled: false })
    const convert = buildInstantFrameRequest('convert_subtitles', [1])
    assert.equal(convert?.render_mode, 'convert')
    assert.deepEqual(convert?.convert_settings, queueStore.getState().convert)
    assert.equal('subtitle_preview' in (convert ?? {}), false)

    queueStore.setState({ convertEnabled: false, subtitlesEnabled: true })
    const subtitle = buildInstantFrameRequest('convert_subtitles', [1])
    assert.equal(subtitle?.render_mode, 'subtitle')
    assert.deepEqual(subtitle?.subtitle_preview, {
      enabled: true,
      checkpoint: queueStore.getState().subtitle.checkpoint,
      task: queueStore.getState().subtitle.task ?? 'transcribe',
    })
    assert.equal('convert_settings' in (subtitle ?? {}), false)
  })

  it('prefers the convert preview when both convert and subtitles are on', () => {
    queueStore.setState({ convertEnabled: true, subtitlesEnabled: true })
    assert.equal(buildInstantFrameRequest('convert_subtitles', [1])?.render_mode, 'convert')
  })

  it('sends blur_backend for deblur only, and maps an off setting to auto there', () => {
    queueStore.setState({ restoration: { ...INITIAL_QUEUE_STATE.restoration, blur_backend: 'off' } })
    assert.equal(buildInstantFrameRequest('deblur', [1])?.blur_backend, 'auto')
    assert.equal(buildInstantFrameRequest('demosaic', [1])?.blur_backend, 'off')
    queueStore.setState({ restoration: { ...INITIAL_QUEUE_STATE.restoration, blur_backend: 'restormer_motion' } })
    assert.equal(buildInstantFrameRequest('deblur', [1])?.blur_backend, 'restormer_motion')
  })

  it('chains upscale into the render when enabled, and uses the multi path for deblur', () => {
    queueStore.setState({ chainUpscale: true })
    const demo = buildInstantFrameRequest('demosaic', [1])
    assert.equal(demo?.render_mode, 'demosaic_and_upscale')
    assert.equal(demo?.upscale_model_id, queueStore.getState().upscale.model_id)
    assert.equal(demo?.scale_factor, 4)
    assert.equal(buildInstantFrameRequest('deblur', [1])?.render_mode, 'multi')
    queueStore.setState({ chainUpscale: false })
    assert.equal(buildInstantFrameRequest('demosaic', [1])?.render_mode, 'demosaic')
  })

  it('sends face identity only when a face feature is on, and renders face-only when general restoration is off', () => {
    assert.equal('face_identity' in (buildInstantFrameRequest('demosaic', [1]) ?? {}), false)
    queueStore.setState({ faceIdentity: { ...INITIAL_QUEUE_STATE.faceIdentity, face_identity_lock_enabled: true } })
    assert.equal('face_identity' in (buildInstantFrameRequest('demosaic', [1]) ?? {}), true)
    queueStore.setState({
      restoration: { ...INITIAL_QUEUE_STATE.restoration, restore_general_enabled: false },
      faceIdentity: { ...INITIAL_QUEUE_STATE.faceIdentity, face_enhancement_enabled: true },
    })
    assert.equal(buildInstantFrameRequest('demosaic', [1])?.render_mode, 'face')
  })

  it('clamps an explicit LTX strength and defaults when it is unset', () => {
    queueStore.setState({ restoration: { ...INITIAL_QUEUE_STATE.restoration, ltx_strength: 3 } })
    assert.equal(buildInstantFrameRequest('demosaic', [1])?.restoration_strength, 1.5)
    queueStore.setState({ restoration: { ...INITIAL_QUEUE_STATE.restoration, ltx_strength: 0 } })
    assert.equal(buildInstantFrameRequest('demosaic', [1])?.restoration_strength, 0.2)
    queueStore.setState({ restoration: { ...INITIAL_QUEUE_STATE.restoration, ltx_strength: null } })
    assert.equal(buildInstantFrameRequest('demosaic', [1])?.restoration_strength, 1.05)
  })

  it('applies the global propagation and trim range to strokes that were painted without it', () => {
    queueStore.setState({ coverageMode: 'manual_brush' })
    timelineStore.setState({ trimInFrame: 5, trimOutFrame: 20 })
    stageStore.setState({
      propagateMode: 'bbox_track',
      manualStrokes: [{
        stroke_id: 's1', frame_index: 7, propagate_mode: 'none', points: [[0.5, 0.5]], radius_px: 10, erase: false,
      }],
    })
    const request = buildInstantFrameRequest('demosaic', [1])
    assert.deepEqual(request?.manual_strokes?.[0], {
      stroke_id: 's1', frame_index: 7, propagate_mode: 'bbox_track', start_frame: 5, end_frame: 20,
      points: [[0.5, 0.5]], radius_px: 10, erase: false,
    })
  })

  it('converts a stored crop box from corners to x, y, width, height', () => {
    stageStore.setState({ cropBox: [0.1, 0.2, 0.5, 0.9] })
    const request = buildInstantFrameRequest('demosaic', [1])
    assert.deepEqual(request?.roi_box, [0.1, 0.2, 0.5 - 0.1, 0.9 - 0.2])
  })
})

describe('InstantFrameSessionClient recovery and staging', () => {
  class ScriptedSocket implements InstantFrameSocketLike {
    static instances: ScriptedSocket[] = []
    binaryType = 'blob'
    readyState = 0
    readonly sent: string[] = []
    readonly listeners = new Map<string, Array<(payload: any) => void>>()

    constructor(_url: string) {
      ScriptedSocket.instances.push(this)
    }

    addEventListener(type: 'open', listener: () => void): void
    addEventListener(type: 'message', listener: (event: { data: unknown }) => void): void
    addEventListener(type: 'error', listener: () => void): void
    addEventListener(type: 'close', listener: (event: { code?: number; reason?: string }) => void): void
    // Test double: payloads differ per event, so the listener accepts any payload.
    addEventListener(type: string, listener: (payload: any) => void): void {
      this.listeners.set(type, [...(this.listeners.get(type) ?? []), listener])
    }

    send(data: string | ArrayBuffer | Uint8Array): void {
      this.sent.push(String(data))
    }

    close(): void {
      this.readyState = 3
    }

    emit(type: string, payload?: unknown): void {
      if (type === 'open') this.readyState = 1
      for (const listener of this.listeners.get(type) ?? []) listener(payload)
    }
  }

  const png = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC'
  const fakeFetch = (async () => new Response(JSON.stringify({
    frame_index: 3, original_data_url: png, rendered_data_url: png, render_ms: 5, model_used: 'kiyo-v4',
  }), { status: 200, headers: { 'Content-Type': 'application/json' } })) as typeof fetch

  it('returns from HTTP fallback to the binary WebSocket after the cooldown, and holds requests inside it', async () => {
    ScriptedSocket.instances = []
    const client = new InstantFrameSessionClient({
      connection: CONNECTED,
      webSocketImpl: ScriptedSocket,
      fetchImpl: fakeFetch,
      wsReconnectCooldownMs: 40,
      urlImpl: { createObjectURL: () => 'blob:fe-test', revokeObjectURL: () => undefined },
    })
    const base = { path: 'F:\\clip.mp4', media_kind: 'video' as const, frame_index: 3, render_mode: 'demosaic', coverage_mode: 'auto_spans' as const }

    client.requestFrame({ ...base, tiers: [1] })
    const first = ScriptedSocket.instances[0]!
    first.emit('close', { code: 1006, reason: 'abnormal' })
    assert.equal(client.getState(), 'fallback_http')

    // Inside the cooldown the request goes over HTTP and no new socket is opened.
    client.requestFrame({ ...base, tiers: [1] })
    assert.equal(ScriptedSocket.instances.length, 1)

    await wait(60)
    const seq = client.requestFrame({ ...base, tiers: [1] })
    assert.equal(ScriptedSocket.instances.length, 2)
    const recovered = ScriptedSocket.instances[1]!
    recovered.emit('open')
    recovered.emit('message', { data: JSON.stringify({ type: 'auth.ok', session_id: 's-2' }) })
    assert.equal(client.getState(), 'connected')
    const sentSeqs = recovered.sent.map((raw) => JSON.parse(raw)).filter((msg) => msg.type === 'preview.request').map((msg) => msg.request_seq)
    assert.deepEqual(sentSeqs, [seq])
    client.close()
  })

  it('uploads a browser file as raw bytes with the session token and an encoded filename', async () => {
    const seen: Array<{ url: string; init: RequestInit }> = []
    const file = new File([new Uint8Array([1, 2, 3])], 'my clip.mp4', { type: 'video/mp4' })
    const result = await uploadBrowserMediaToCore(CONNECTED, file, {
      fetchImpl: (async (url: string | URL | Request, init?: RequestInit) => {
        seen.push({ url: String(url), init: init ?? {} })
        return new Response(JSON.stringify({ path: 'F:\\staging\\my clip.mp4' }), { status: 200 })
      }) as typeof fetch,
    })
    assert.deepEqual(result, { ok: true, value: { path: 'F:\\staging\\my clip.mp4' } })
    assert.equal(seen[0]?.url, `http://127.0.0.1:${CONNECTED.port}/api/v1/preview/stage-upload`)
    const headers = seen[0]?.init.headers as Record<string, string>
    assert.equal(headers.Authorization, `Bearer ${CONNECTED.sessionToken}`)
    assert.equal(headers['X-Nirmal-Filename'], encodeURIComponent('my clip.mp4'))
    assert.equal(headers['Content-Type'], 'video/mp4')
    assert.equal(seen[0]?.init.body, file)
  })

  it('reports a core without the staging route as a rejected upload, and never calls out when disconnected', async () => {
    let calls = 0
    const missing = await uploadBrowserMediaToCore(CONNECTED, new File(['x'], 'a.png', { type: 'image/png' }), {
      fetchImpl: (async () => { calls += 1; return new Response('{}', { status: 404 }) }) as typeof fetch,
    })
    assert.equal(missing.ok, false)
    assert.equal(calls, 1)
    const offline = await uploadBrowserMediaToCore({ ...CONNECTED, connected: false }, new File(['x'], 'a.png'), {
      fetchImpl: (async () => { calls += 1; return new Response('{}') }) as typeof fetch,
    })
    assert.equal(offline.ok, false)
    assert.equal(calls, 1)
  })
})

describe('stage store selector defaults', () => {
  it('keeps the initial stage and timeline states well-formed for the bridge and the strip', () => {
    assert.equal(INITIAL_STAGE_STATE.propagateMode, 'none')
    assert.equal(INITIAL_TIMELINE_STATE.muted, false)
    assert.equal(stageNoticeStore.getState().previewHint, null)
  })
})
