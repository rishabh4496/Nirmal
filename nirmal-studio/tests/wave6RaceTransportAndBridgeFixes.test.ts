import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, afterEach, before, describe, it } from 'node:test'

import type { InstantFrameRequestInput } from '../src/lib/previewClient.ts'
import { queueStore, queueActions } from '../src/stores/queueStore.ts'
import { stageStore } from '../src/stores/stageStore.ts'
import { clearStrokes, commitStroke } from '../src/stage/paintStrokes.ts'
import { resolveTransportShortcut, type TransportKeyInput } from '../src/stage/transport.ts'
import { isIgnoredRequestError, previewModelId } from '../src/stage/useInstantFrameBridge.ts'

const root = new URL('../', import.meta.url)
const readSource = (path: string) => readFileSync(new URL(path, root), 'utf8')

const keyInput = (overrides: Partial<TransportKeyInput>): TransportKeyInput => ({
  key: 'k',
  shift: false,
  ctrlOrMeta: false,
  alt: false,
  repeat: false,
  editable: false,
  onButton: false,
  spaceHeld: false,
  ...overrides,
})

describe('W6-RACE-01 held K does not flicker play/pause', () => {
  it('toggles playback once for a fresh K press', () => {
    assert.deepEqual(resolveTransportShortcut(keyInput({ key: 'k' })), { kind: 'playPause' })
    assert.deepEqual(resolveTransportShortcut(keyInput({ key: 'K' })), { kind: 'playPause' })
  })

  it('ignores OS auto-repeat for K, matching Space', () => {
    assert.equal(resolveTransportShortcut(keyInput({ key: 'k', repeat: true })), null)
    assert.equal(resolveTransportShortcut(keyInput({ key: ' ', repeat: true })), null)
  })

  it('keeps the neighbouring transport keys unchanged', () => {
    assert.deepEqual(resolveTransportShortcut(keyInput({ key: 'j' })), { kind: 'slower' })
    assert.deepEqual(resolveTransportShortcut(keyInput({ key: 'l' })), { kind: 'faster' })
    assert.deepEqual(resolveTransportShortcut(keyInput({ key: 'ArrowLeft', shift: true })), { kind: 'step', frames: -10 })
  })
})

describe('W6-RACE-02 late request errors after a clip switch', () => {
  it('ignores a request-scoped error when nothing is in flight', () => {
    assert.equal(isIgnoredRequestError(5, null), true)
    assert.equal(isIgnoredRequestError(0, null), true)
  })

  it('ignores a request-scoped error for a superseded request', () => {
    assert.equal(isIgnoredRequestError(4, 5), true)
    assert.equal(isIgnoredRequestError(6, 5), true)
  })

  it('surfaces a request-scoped error for the request on screen', () => {
    assert.equal(isIgnoredRequestError(5, 5), false)
  })

  it('always surfaces connection-level errors, with or without a request in flight', () => {
    assert.equal(isIgnoredRequestError(null, null), false)
    assert.equal(isIgnoredRequestError(null, 5), false)
    assert.equal(isIgnoredRequestError(undefined, null), false)
  })

  it('is wired into the bridge error handler ahead of the error notice', () => {
    const source = readSource('src/stage/useInstantFrameBridge.ts')
    assert.match(source, /if \(isIgnoredRequestError\(error\.requestSeq, sent\?\.seq \?\? null\)\) return/)
    const guard = source.indexOf('isIgnoredRequestError(error.requestSeq')
    const notice = source.indexOf('stageNoticeStore.setState({ previewError: { code: String(error.code)', guard)
    assert.ok(guard > 0 && notice > guard, 'the request guard must run before the error notice is set')
  })
})

describe('W6-RACE-04 convert and subtitle preview provenance', () => {
  const base = { frame_index: 0, tiers: [1] } as unknown as InstantFrameRequestInput
  const request = (fields: Partial<InstantFrameRequestInput>): InstantFrameRequestInput => ({
    ...base,
    restoration_model_id: 'kiyo-v4',
    ...fields,
  } as InstantFrameRequestInput)

  it('labels a convert preview with its codec instead of the restoration model', () => {
    const label = previewModelId('convert_subtitles', request({
      render_mode: 'convert',
      convert_settings: { codec: 'av1', bit_depth: 10 },
    }))
    assert.equal(label, 'convert:av1')
    assert.notEqual(label, 'kiyo-v4')
  })

  it('labels a subtitle preview with its checkpoint instead of the restoration model', () => {
    const label = previewModelId('convert_subtitles', request({
      render_mode: 'subtitle',
      subtitle_preview: { enabled: true, checkpoint: 'whisper-small', task: 'transcribe' },
    }))
    assert.equal(label, 'subtitle:whisper-small')
    assert.notEqual(label, 'kiyo-v4')
  })

  it('falls back to "unknown" when a convert or subtitle detail is missing', () => {
    assert.equal(previewModelId('convert_subtitles', request({ render_mode: 'convert' })), 'convert:unknown')
    assert.equal(previewModelId('convert_subtitles', request({ render_mode: 'subtitle' })), 'subtitle:unknown')
  })

  it('keeps the restoration and upscale labels for the other workflows', () => {
    assert.equal(previewModelId('demosaic', request({ render_mode: 'demosaic' })), 'kiyo-v4')
    assert.equal(previewModelId('upscale', request({ render_mode: 'upscale', upscale_model_id: 'realesr-x4' })), 'realesr-x4')
  })
})

describe('W6-RACE-03 Clear strokes restores coverage when no strokes remain', () => {
  type StageState = ReturnType<typeof stageStore.getState>
  let savedStage: Pick<StageState, 'activeMedia' | 'manualStrokes' | 'propagateMode'>
  let savedCoverage: ReturnType<typeof queueStore.getState>['coverageMode']

  before(() => {
    const stage = stageStore.getState()
    savedStage = { activeMedia: stage.activeMedia, manualStrokes: stage.manualStrokes, propagateMode: stage.propagateMode }
    savedCoverage = queueStore.getState().coverageMode
  })

  afterEach(() => {
    stageStore.setState({ ...savedStage, manualStrokes: [] })
    queueStore.setState({ coverageMode: savedCoverage })
  })

  after(() => {
    stageStore.setState({ ...savedStage })
    queueStore.setState({ coverageMode: savedCoverage })
  })

  it('returns from manual brush to the previous coverage mode after the last stroke is cleared', () => {
    stageStore.setState({
      activeMedia: { id: 'wave6-image', path: 'F:\\wave6\\still.png', mediaKind: 'image' } as unknown as StageState['activeMedia'],
      manualStrokes: [],
    })
    queueActions.setCoverageMode('auto_spans')
    commitStroke([[0.1, 0.1], [0.2, 0.2]])
    assert.equal(queueStore.getState().coverageMode, 'manual_brush')
    assert.equal(stageStore.getState().manualStrokes.length, 1)

    clearStrokes()

    assert.equal(stageStore.getState().manualStrokes.length, 0)
    assert.equal(queueStore.getState().coverageMode, 'auto_spans')
  })

  it('is wired to the Specialist Deck button through the paint module', () => {
    const source = readSource('src/deck/RestorationPanels.tsx')
    assert.match(source, /import \{ clearStrokes \} from '\.\.\/stage\/paintStrokes\.ts'/)
    assert.match(source, /onClick=\{clearStrokes\}/)
    assert.doesNotMatch(source, /stageActions\.clearStrokes/)
  })

  it('keeps RestorationPanels under the 350 line limit', () => {
    const lines = readSource('src/deck/RestorationPanels.tsx').split('\n').length
    assert.ok(lines < 350, `RestorationPanels.tsx has ${lines} lines`)
  })
})

describe('W6 excluded-span CSS selector', () => {
  it('adds the data-excluded selector to the aria-pressed highlight block', () => {
    const css = readSource('src/styles/strip.css')
    assert.match(css, /\.op-timeline-strip \.op-btn\[aria-pressed='true'\],\s*\.op-strip-btn\[data-excluded='true'\]\s*\{/)
  })
})
