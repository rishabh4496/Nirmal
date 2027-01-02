import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { after, before, beforeEach, describe, it } from 'node:test'
import { createServer } from 'vite'

import type { MediaBinItem } from '../src/contracts/opticalStudioContract.ts'

type QueueModule = typeof import('../src/stores/queueStore.ts')
type StageModule = typeof import('../src/stores/stageStore.ts')
type BridgeModule = typeof import('../src/stage/useInstantFrameBridge.ts')
type SubmitModule = typeof import('../src/deck/deckSubmit.tsx')
type ChainBarModule = typeof import('../src/deck/StageChainBar.tsx')
type GuidanceModule = typeof import('../src/lib/studioGuidance.ts')

let server: Awaited<ReturnType<typeof createServer>>
let queue: QueueModule
let stage: StageModule
let bridge: BridgeModule
let submit: SubmitModule
let chainBar: ChainBarModule
let guidance: GuidanceModule

const read = (relative: string) => readFileSync(new URL(`../${relative}`, import.meta.url), 'utf8')
const lineCount = (relative: string) => read(relative).split('\n').length - 1

const videoItem = (overrides: Partial<MediaBinItem> = {}): MediaBinItem => ({
  id: 'clip-w7',
  path: 'F:\\Videos\\clip-w7.mp4',
  name: 'clip-w7.mp4',
  mediaKind: 'video',
  width: 1280,
  height: 720,
  fps: 24,
  frameCount: 240,
  durationSeconds: 10,
  codec: 'MP4',
  thumbnailUrl: null,
  ...overrides,
} as MediaBinItem)

const CONTEXT = { manualStrokes: [], propagateMode: 'none', spanFrames: null, licenseAccepted: true } as const

before(async () => {
  server = await createServer({
    root: new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1'),
    logLevel: 'silent',
    appType: 'custom',
    server: { middlewareMode: true, hmr: false, ws: false },
  })
  // Every module comes from one Vite graph, so the stores the builders and the chip bar read are the same instances.
  queue = await server.ssrLoadModule('/src/stores/queueStore.ts') as QueueModule
  stage = await server.ssrLoadModule('/src/stores/stageStore.ts') as StageModule
  bridge = await server.ssrLoadModule('/src/stage/useInstantFrameBridge.ts') as BridgeModule
  submit = await server.ssrLoadModule('/src/deck/deckSubmit.tsx') as SubmitModule
  chainBar = await server.ssrLoadModule('/src/deck/StageChainBar.tsx') as ChainBarModule
  guidance = await server.ssrLoadModule('/src/lib/studioGuidance.ts') as GuidanceModule
})

after(async () => {
  await server.close()
})

beforeEach(() => {
  queue.queueStore.setState({ ...queue.INITIAL_QUEUE_STATE })
  stage.stageStore.setState({ activeMedia: videoItem(), mediaBin: [videoItem()] })
})

const withState = (partial: Partial<ReturnType<typeof queue.queueStore.getState>>) => ({
  ...queue.INITIAL_QUEUE_STATE,
  ...partial,
})

describe('W7 multi-select: chain flags and stage helpers', () => {
  it('defaults both new chain flags to off and clears them on reset and resetSettings', () => {
    assert.equal(queue.INITIAL_QUEUE_STATE.chainDemosaic, false)
    assert.equal(queue.INITIAL_QUEUE_STATE.chainDeblur, false)
    queue.queueStore.setState({ chainDemosaic: true, chainDeblur: true })
    queue.queueActions.resetSettings()
    assert.equal(queue.queueStore.getState().chainDemosaic, false)
    assert.equal(queue.queueStore.getState().chainDeblur, false)
    queue.queueStore.setState({ chainDemosaic: true, chainDeblur: true })
    queue.queueActions.reset()
    assert.equal(queue.queueStore.getState().chainDemosaic, false)
    assert.equal(queue.queueStore.getState().chainDeblur, false)
  })

  it('setChain writes the new flags alongside the existing ones', () => {
    queue.queueActions.setChain({ chainDemosaic: true, chainDeblur: true })
    assert.equal(queue.queueStore.getState().chainDemosaic, true)
    assert.equal(queue.queueStore.getState().chainDeblur, true)
  })

  it('isStageEnabled counts the focused stage and its chain flag, and convert_subtitles answers to chainSubtitles', () => {
    const state = withState({ workflowMode: 'demosaic' })
    assert.equal(queue.isStageEnabled(state, 'demosaic'), true)
    assert.equal(queue.isStageEnabled(state, 'deblur'), false)
    assert.equal(queue.isStageEnabled({ ...state, chainDeblur: true }, 'deblur'), true)
    assert.equal(queue.isStageEnabled({ ...state, chainSubtitles: true }, 'convert_subtitles'), true)
    assert.equal(queue.isStageEnabled(withState({ workflowMode: 'convert_subtitles' }), 'convert_subtitles'), true)
  })

  it('getActiveStages lists the enabled stages in pipeline order', () => {
    assert.deepEqual(queue.getActiveStages(withState({ workflowMode: 'demosaic' })), ['demosaic'])
    assert.deepEqual(
      queue.getActiveStages(withState({ workflowMode: 'upscale', chainDemosaic: true, chainSubtitles: true })),
      ['demosaic', 'upscale', 'convert_subtitles'],
    )
    assert.deepEqual(
      queue.getActiveStages(withState({ workflowMode: 'convert_subtitles', chainDeblur: true, chainUpscale: true })),
      ['deblur', 'upscale', 'convert_subtitles'],
    )
  })

  it('toggleStageChain flips a secondary stage and leaves the focused stage alone', () => {
    queue.queueActions.toggleStageChain('deblur')
    assert.equal(queue.queueStore.getState().chainDeblur, true)
    assert.equal(queue.queueStore.getState().workflowMode, 'demosaic')
    queue.queueActions.toggleStageChain('deblur')
    assert.equal(queue.queueStore.getState().chainDeblur, false)
  })

  it('turning off the focused stage hands focus to the next active stage without losing it to the chain', () => {
    queue.queueActions.setChain({ chainDeblur: true })
    queue.queueActions.toggleStageChain('demosaic')
    const after = queue.queueStore.getState()
    assert.equal(after.workflowMode, 'deblur')
    assert.equal(after.chainDeblur, false)
    assert.equal(after.chainDemosaic, false)
    assert.deepEqual(queue.getActiveStages(after), ['deblur'])
  })

  it('refuses to turn off the last remaining stage', () => {
    queue.queueActions.toggleStageChain('demosaic')
    assert.equal(queue.queueStore.getState().workflowMode, 'demosaic')
    assert.deepEqual(queue.getActiveStages(queue.queueStore.getState()), ['demosaic'])
  })

  it('focusStage moves focus without growing the active set, and clears the focused stage from the chain', () => {
    queue.queueActions.setChain({ chainDeblur: true })
    queue.queueActions.focusStage('deblur')
    const after = queue.queueStore.getState()
    assert.equal(after.workflowMode, 'deblur')
    assert.equal(after.chainDeblur, false)
    assert.deepEqual(queue.getActiveStages(after), ['deblur'])
  })
})

describe('W7 multi-select: resolveUpscaleMode', () => {
  it('keeps the single-stage modes identical when nothing is chained', () => {
    assert.equal(queue.resolveUpscaleMode(withState({ workflowMode: 'demosaic' })), 'restore_only')
    assert.equal(queue.resolveUpscaleMode(withState({ workflowMode: 'deblur' })), 'restore_only')
    assert.equal(queue.resolveUpscaleMode(withState({ workflowMode: 'upscale' })), 'upscale_only')
    assert.equal(queue.resolveUpscaleMode(withState({ workflowMode: 'demosaic', chainSubtitles: true })), 'restore_only_and_subtitle')
    assert.equal(queue.resolveUpscaleMode(withState({ workflowMode: 'convert_subtitles' })), 'convert_only')
    assert.equal(queue.resolveUpscaleMode(withState({ workflowMode: 'convert_subtitles', subtitlesEnabled: true })), 'convert_and_subtitle')
  })

  it('combines de-mosaic and deblur into one restoration run, with upscale when chained', () => {
    assert.equal(queue.resolveUpscaleMode(withState({ workflowMode: 'demosaic', chainDeblur: true })), 'restore_only')
    assert.equal(queue.resolveUpscaleMode(withState({ workflowMode: 'demosaic', chainDeblur: true, chainUpscale: true })), 'restore_then_upscale')
    assert.equal(queue.resolveUpscaleMode(withState({ workflowMode: 'deblur', chainDemosaic: true, chainSubtitles: true })), 'restore_only_and_subtitle')
  })

  it('resolves restoration chained into upscale, with subtitles when chained', () => {
    assert.equal(queue.resolveUpscaleMode(withState({ workflowMode: 'upscale', chainDemosaic: true })), 'restore_then_upscale')
    assert.equal(
      queue.resolveUpscaleMode(withState({ workflowMode: 'upscale', chainDeblur: true, chainSubtitles: true })),
      'restore_then_upscale_and_subtitle',
    )
  })

  it('resolves convert & subtitles combined with restoration or upscale, honoring subtitlesEnabled or chainSubtitles', () => {
    assert.equal(queue.resolveUpscaleMode(withState({ workflowMode: 'convert_subtitles', chainDemosaic: true })), 'restore_only')
    assert.equal(queue.resolveUpscaleMode(withState({ workflowMode: 'convert_subtitles', chainUpscale: true })), 'upscale_only')
    assert.equal(
      queue.resolveUpscaleMode(withState({ workflowMode: 'convert_subtitles', chainUpscale: true, chainSubtitles: true })),
      'upscale_only_and_subtitle',
    )
    assert.equal(
      queue.resolveUpscaleMode(withState({ workflowMode: 'convert_subtitles', chainDeblur: true, chainUpscale: true, subtitlesEnabled: true })),
      'restore_then_upscale_and_subtitle',
    )
  })
})

describe('W7 multi-select: restoration settings and still images', () => {
  const build = (state: ReturnType<typeof queue.queueStore.getState>) => queue.buildRestorationSettings(state, CONTEXT as never)

  it('processes mosaic and blur spans together when de-mosaic and deblur are both on', () => {
    const settings = build(withState({
      workflowMode: 'demosaic',
      chainDeblur: true,
      restoration: { ...queue.INITIAL_QUEUE_STATE.restoration, blur_backend: 'restormer_motion' },
    }))
    assert.equal(settings.blur_backend, 'restormer_motion')
    assert.equal(settings.selected_artifact_types, null)
  })

  it('maps an off blur backend to auto when both passes are on', () => {
    const settings = build(withState({
      workflowMode: 'deblur',
      chainDemosaic: true,
      restoration: { ...queue.INITIAL_QUEUE_STATE.restoration, blur_backend: 'off' },
    }))
    assert.equal(settings.blur_backend, 'auto')
    assert.equal(settings.selected_artifact_types, null)
  })

  it('keeps deblur-only restricted to blur artifact types', () => {
    const settings = build(withState({
      workflowMode: 'deblur',
      restoration: { ...queue.INITIAL_QUEUE_STATE.restoration, blur_backend: 'restormer_defocus' },
    }))
    assert.equal(settings.blur_backend, 'restormer_defocus')
    assert.deepEqual(settings.selected_artifact_types, [...queue.DEBLUR_ARTIFACT_TYPES])
  })

  it('keeps de-mosaic-only blur off, even when a deblur choice is stored', () => {
    const settings = build(withState({
      workflowMode: 'demosaic',
      restoration: { ...queue.INITIAL_QUEUE_STATE.restoration, blur_backend: 'restormer_motion' },
    }))
    assert.equal(settings.blur_backend, 'off')
    assert.notDeepEqual(settings.selected_artifact_types, [...queue.DEBLUR_ARTIFACT_TYPES])
  })

  it('sends blur rescue and upscale for still images whenever those stages are chained', () => {
    const settings = submit.stillImageSettings(withState({
      workflowMode: 'demosaic',
      chainDeblur: true,
      chainUpscale: true,
      restoration: { ...queue.INITIAL_QUEUE_STATE.restoration, blur_backend: 'restormer_motion' },
    }))
    assert.equal(settings.blur_rescue_enabled, true)
    assert.equal(settings.blur_backend, 'restormer_motion')
    assert.equal(settings.upscale_enabled, true)
  })
})

describe('W7 multi-select: instant frame requests', () => {
  it('renders both restoration passes as multi with a live blur backend', () => {
    queue.queueStore.setState({
      chainDeblur: true,
      restoration: { ...queue.INITIAL_QUEUE_STATE.restoration, blur_backend: 'restormer_motion' },
    })
    const request = bridge.buildInstantFrameRequest('demosaic', [1])
    assert.equal(request?.render_mode, 'multi')
    assert.equal(request?.blur_backend, 'restormer_motion')
  })

  it('renders deblur with de-mosaic chained as multi, and deblur with upscale as multi', () => {
    queue.queueStore.setState({ chainDemosaic: true })
    assert.equal(bridge.buildInstantFrameRequest('deblur', [1])?.render_mode, 'multi')
    queue.queueStore.setState({ chainDemosaic: false })
    assert.equal(bridge.buildInstantFrameRequest('upscale', [1])?.render_mode, 'upscale')
    queue.queueStore.setState({ chainDeblur: true })
    assert.equal(bridge.buildInstantFrameRequest('upscale', [1])?.render_mode, 'multi')
    assert.notEqual(bridge.buildInstantFrameRequest('upscale', [1])?.blur_backend, 'off')
  })

  it('carries a subtitle preview beside any restoration or upscale render when subtitles are chained', () => {
    queue.queueStore.setState({ chainSubtitles: true })
    const request = bridge.buildInstantFrameRequest('upscale', [1])
    assert.equal(request?.render_mode, 'upscale')
    assert.deepEqual(request?.subtitle_preview, {
      enabled: true,
      checkpoint: queue.queueStore.getState().subtitle.checkpoint,
      task: queue.queueStore.getState().subtitle.task ?? 'transcribe',
    })
    assert.ok(request?.upscale_model_id)
  })

  it('labels a subtitle riding beside a restoration render with the restoration model', () => {
    queue.queueStore.setState({ chainSubtitles: true, restoration: { ...queue.INITIAL_QUEUE_STATE.restoration, model_id: 'kiyo-v4' } })
    const request = bridge.buildInstantFrameRequest('demosaic', [1])
    assert.ok(request?.subtitle_preview)
    assert.equal(bridge.previewModelId('demosaic', request!), 'kiyo-v4')
  })

  it('sends no subtitle preview and keeps the single-stage render when nothing is chained', () => {
    const request = bridge.buildInstantFrameRequest('demosaic', [1])
    assert.equal(request?.render_mode, 'demosaic')
    assert.equal(request?.blur_backend, 'off')
    assert.equal('subtitle_preview' in (request ?? {}), false)
  })
})

describe('W7 multi-select: chip bar, guidance and deck/topbar contracts', () => {
  it('renders one chip per stage, pressed exactly when that stage is in the pipeline', () => {
    queue.queueActions.setChain({ chainUpscale: true })
    const html = renderToStaticMarkup(createElement(chainBar.StageChainBar))
    assert.match(html, /data-stage="demosaic"[^>]*aria-pressed="true"/)
    assert.match(html, /data-stage="deblur"[^>]*aria-pressed="false"/)
    assert.match(html, /data-stage="upscale"[^>]*aria-pressed="true"/)
    assert.match(html, /data-stage="convert_subtitles"[^>]*aria-pressed="false"/)
    assert.match(html, /Active Pipeline/)
    assert.match(html, /aria-label="Info: Multi-stage pipeline"/)
  })

  it('documents multi-stage chaining in the guidance dictionary', () => {
    const entry = guidance.getStudioGuidance('deck.pipeline')
    assert.equal(entry.title, 'Multi-stage pipeline')
    assert.ok(entry.whatItDoes.length > 0 && entry.clipEffect.length > 0 && entry.recommendation.length > 0)
  })

  it('wires the top bar pills to focus on click and to toggle the chain on Shift or Ctrl+click', () => {
    const topBar = read('src/layout/TopBar.tsx')
    assert.match(topBar, /className="op-mode-chain-toggle"\s+aria-pressed=\{chained\}/)
    assert.match(topBar, /aria-label=\{`Include \$\{label\} in multi-stage pipeline`\}/)
    assert.match(topBar, /title=\{`Combine \$\{label\} with active pipeline \(\+ \/ Ctrl\+Click\)`\}/)
    assert.match(topBar, /event\.shiftKey \|\| event\.ctrlKey \|\| event\.metaKey\) queueActions\.toggleStageChain\(mode\)/)
    assert.match(topBar, /data-chained=\{chained && activeStages\.length > 1 \? 'true' : undefined\}/)
    assert.ok(lineCount('src/layout/TopBar.tsx') < 350, 'TopBar.tsx must stay under 350 lines')
  })

  it('mounts the chip bar at the top of the deck and keeps the deck under its 350-line cap', () => {
    const deck = read('src/deck/SpecialistDeck.tsx')
    assert.match(deck, /import \{ StageChainBar \} from '\.\/StageChainBar\.tsx'/)
    assert.match(deck, /<StageChainBar \/>\r?\n\s+\{!converting && <PresetBar \/>\}/)
    assert.match(deck, /\{\(workflowMode === 'deblur' \|\| config\.chainDeblur\) && \(/)
    assert.ok(lineCount('src/deck/SpecialistDeck.tsx') < 350, 'SpecialistDeck.tsx must stay under 350 lines')
  })

  it('styles the chain toggle, highlighted pills, chips and pipeline count inside the components layer', () => {
    const css = read('src/styles/app.css')
    const layer = css.slice(css.lastIndexOf('@layer components {'))
    for (const selector of ['.op-mode-pill-wrap', '.op-mode-chain-toggle', ".op-mode-pill[data-chained='true'][aria-pressed='false']", '.op-pipeline-chain', '.op-stage-chain', '.op-stage-chip']) {
      assert.ok(layer.includes(selector), `${selector} must be styled`)
    }
  })
})
