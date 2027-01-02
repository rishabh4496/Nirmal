/**
 * Wave 3 studio polish and frontend workflow fixes: W3-UI-01..07, W3-BRG-05/06, and the still-image
 * settings forwarded by the deck. Modules that load in Node run through one SSR graph, so they share the
 * stores the components use. Focus handling and effect wiring need a DOM this suite does not have, so
 * those are checked against their source, the same way the wave 2 suite guards component wiring.
 */
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { after, before, afterEach, describe, it, mock } from 'node:test'
import { createServer } from 'vite'

import {
  LICENSE_CHANGE_EVENT,
  LICENSE_PUSH_TIMEOUT_MS,
  pushLicenseChoice,
  storeLicenseChoice,
} from '../src/lib/licenseAcceptance.ts'
import type { MediaBinItem } from '../src/contracts/opticalStudioContract.ts'
import type { CoreConnection } from '../src/lib/coreClient.ts'

type Server = Awaited<ReturnType<typeof createServer>>
type QueueModule = typeof import('../src/stores/queueStore.ts')
type StageModule = typeof import('../src/stores/stageStore.ts')
type StoresIndex = typeof import('../src/stores/index.ts')
type DeckSubmitModule = typeof import('../src/deck/deckSubmit.tsx')
type UpdaterModule = typeof import('../src/lib/updaterClient.ts')
type DropzoneModule = typeof import('../src/components/MediaDropzone.tsx')
type PaintBarModule = typeof import('../src/paint/PaintBar.tsx')

const STUDIO_ROOT = fileURLToPath(new URL('..', import.meta.url))
const readSource = (relative: string) => readFileSync(join(STUDIO_ROOT, relative), 'utf8')
/** Physical lines, not counting the empty string after a trailing newline. */
const lineCount = (relative: string) => {
  const text = readSource(relative)
  return text.split(/\r?\n/).length - (text.endsWith('\n') ? 1 : 0)
}

const CONNECTED = {
  connected: true, port: 51234, sessionToken: 'wave3-token', statusMessage: 'connected',
} as unknown as CoreConnection

const still: MediaBinItem = {
  id: 'still', path: 'F:\\Images\\still.png', name: 'still.png', mediaKind: 'image',
  width: 640, height: 480, fps: null, frameCount: 1, durationSeconds: null, codec: 'png',
  thumbnailUrl: null, sizeBytes: 1,
}

const memoryStorage = () => {
  const values = new Map<string, string>()
  return {
    getItem: (key: string) => values.get(key) ?? null,
    setItem: (key: string, value: string) => { values.set(key, value) },
  }
}

let server: Server
let queue: QueueModule
let stage: StageModule
let stores: StoresIndex
let submit: DeckSubmitModule
let updater: UpdaterModule

before(async () => {
  server = await createServer({
    root: STUDIO_ROOT.replace(/[\\/]+$/, ''),
    logLevel: 'silent',
    appType: 'custom',
    server: { middlewareMode: true, hmr: false, ws: false },
  })
  queue = await server.ssrLoadModule('/src/stores/queueStore.ts') as QueueModule
  stage = await server.ssrLoadModule('/src/stores/stageStore.ts') as StageModule
  stores = await server.ssrLoadModule('/src/stores/index.ts') as StoresIndex
  submit = await server.ssrLoadModule('/src/deck/deckSubmit.tsx') as DeckSubmitModule
  updater = await server.ssrLoadModule('/src/lib/updaterClient.ts') as UpdaterModule
})

after(async () => {
  await server.close()
})

afterEach(() => {
  queue.queueStore.setState(queue.INITIAL_QUEUE_STATE)
  stage.stageStore.setState({ mediaBin: [], activeMedia: null, cropBox: null, manualStrokes: [] })
})

describe('W3-UI-04 / W3-UI-03: dropzone stylesheet, focus ring, and notices', () => {
  it('imports the dropzone theme from its own stylesheet and keeps the component under 500 lines', () => {
    const src = readSource('src/components/MediaDropzone.tsx')
    assert.match(src, /^import '\.\/MediaDropzone\.css'\s*$/m)
    assert.doesNotMatch(src, /DROPZONE_THEME_CSS/)
    assert.doesNotMatch(src, /<style>/)
    assert.ok(lineCount('src/components/MediaDropzone.tsx') < 500, 'MediaDropzone.tsx must stay under 500 LOC')
  })

  it('keeps the forced-colors focus ring for the dropzone controls in the stylesheet', () => {
    const css = readSource('src/components/MediaDropzone.css')
    assert.match(
      css,
      /@media \(forced-colors: active\) \{\s*\.m3-dropzone-shell button:focus-visible,\s*\.m3-dropzone-shell input:focus-visible \{\s*outline: 2px solid Highlight;\s*outline-offset: 2px;\s*\}\s*\}/,
    )
  })

  it('no longer reports a raw file count for browser picks and drops, so the media bin count speaks alone', () => {
    const src = readSource('src/components/MediaDropzone.tsx')
    assert.doesNotMatch(src, /from the browser\./)
    assert.equal((src.match(/setDropNotice\(null\)/g) ?? []).length, 2)
    const sidebar = readSource('src/layout/MediaBinSidebar.tsx')
    assert.match(sidebar, /setNotice\(added\.length > 0 \? `Staged \$\{added\.length\} of \$\{files\.length\} file\(s\) for the bin\.`/)
  })

  it('renders the overview dropzone without an inline style block', async () => {
    const mod = await server.ssrLoadModule('/src/components/MediaDropzone.tsx') as DropzoneModule
    const html = renderToStaticMarkup(createElement(mod.MediaDropzone, {
      variant: 'overview',
      sources: [],
      onBrowseFiles: () => undefined,
      onBrowseFolder: () => undefined,
      onAddPaths: () => undefined,
    }))
    assert.match(html, /class="m3-dropzone-shell m3-dropzone-overview"/)
    assert.doesNotMatch(html, /<style>/)
  })
})

describe('W3-UI-01: closing Preferences returns focus to the control that opened it', () => {
  it('reads the opener while the dialog is unmounted, and restores focus to it on close', () => {
    const src = readSource('src/drawers/PreferencesModal.tsx')
    assert.match(src, /if \(typeof document !== 'undefined' && !wasOpen\.current\) opener\.current = document\.activeElement/)
    assert.match(src, /if \(target instanceof HTMLElement && target\.isConnected\) target\.focus\(\)/)
    // The old effect read focus after autoFocus had already moved it onto Close.
    assert.doesNotMatch(src, /const previous = typeof document/)
    assert.match(src, /<button type="button" autoFocus onClick=\{onClose\}>Close<\/button>/)
  })
})

describe('W3-UI-02: removing a browser-picked clip revokes its blob URL at once', () => {
  it('prunes blob URLs after the bin and the active clip are updated, and keeps MediaBinSidebar under 350 LOC', () => {
    const src = readSource('src/layout/MediaBinSidebar.tsx')
    assert.match(src, /import \{ pruneBlobUrls, stageStore, useStageStore \} from '\.\.\/stores\/stageStore\.ts'/)
    assert.match(
      src,
      /const remove = \(id: string\) => \{\s*stageStore\.setState\(\{ mediaBin: stageStore\.getState\(\)\.mediaBin\.filter\(\(item\) => item\.id !== id\) \}\)\s*if \(activeId === id\) activateMedia\(stageStore\.getState\(\)\.mediaBin\[0\] \?\? null\)\s*pruneBlobUrls\(\)/,
    )
    assert.ok(lineCount('src/layout/MediaBinSidebar.tsx') < 350, 'MediaBinSidebar.tsx must stay under 350 LOC')
  })
})

describe('W3-UI-05: the weights folder is saved trimmed', () => {
  it('persists the trimmed path, the same value the Add folder button validates', () => {
    const src = readSource('src/drawers/ModelHubDrawer.tsx')
    assert.match(src, /persistRoots\(\[\.\.\.roots, rootInput\.trim\(\)\]\)/)
    assert.doesNotMatch(src, /persistRoots\(\[\.\.\.roots, rootInput\]\)/)
  })
})

describe('W3-UI-06: the paint bar offers only propagation modes deck preflight accepts', () => {
  it('renders optical flow disabled and leaves the other modes enabled', async () => {
    const paint = await server.ssrLoadModule('/src/paint/PaintBar.tsx') as PaintBarModule
    stores.stageStore.setState({ paintActive: true, activeMedia: { ...still, mediaKind: 'video', path: 'F:\\Videos\\clip.mp4' } })
    try {
      const html = renderToStaticMarkup(createElement(paint.PaintBar))
      assert.match(html, /<option[^>]*value="optical_flow"[^>]*disabled=""/)
      assert.doesNotMatch(html, /<option[^>]*value="bbox_track"[^>]*disabled/)
      assert.doesNotMatch(html, /<option[^>]*value="none"[^>]*disabled/)
    } finally {
      stores.stageStore.setState({ paintActive: false, activeMedia: null })
    }
  })
})

describe('W3-UI-07: the Instant Frame HUD announces only its status', () => {
  it('is a group, and its only live region wraps the status and hint, not the frame counter or timings', () => {
    const src = readSource('src/stage/StageChrome.tsx')
    assert.match(src, /aria-label="Instant Frame" role="group"/)
    assert.doesNotMatch(src, /aria-label="Instant Frame" role="status"/)
    const start = src.indexOf('<span role="status"')
    assert.ok(start >= 0, 'the status region must exist')
    // The region runs up to the first line after it that is not part of the status wrapper.
    const region = src.slice(start, src.indexOf('{ready && meta.httpFallback'))
    assert.match(region, /Rendering/)
    assert.match(region, /role="note"/)
    assert.doesNotMatch(region, /frameIndex|elapsed/)
    assert.equal((src.match(/role="status"/g) ?? []).length, 1)
  })
})

describe('W3-BRG-05: the updater reports the shipped version', () => {
  it('matches package.json and the Tauri config', () => {
    const pkg = JSON.parse(readSource('package.json')) as { version: string }
    const tauri = JSON.parse(readSource('src-tauri/tauri.conf.json')) as { version: string }
    assert.equal(updater.CURRENT_APP_VERSION, '2.0.0')
    assert.equal(updater.CURRENT_APP_VERSION, pkg.version)
    assert.equal(updater.CURRENT_APP_VERSION, tauri.version)
  })
})

describe('W3-BRG-06: license choice writes are bounded and announced in the same tab', () => {
  it('uses a ten second timeout for the core write', () => {
    assert.equal(LICENSE_PUSH_TIMEOUT_MS, 10_000)
  })

  it('announces a stored choice on the window so the deck re-reads it without a reload', () => {
    const target = new EventTarget()
    const heard: string[] = []
    target.addEventListener(LICENSE_CHANGE_EVENT, () => heard.push(LICENSE_CHANGE_EVENT))
    Object.assign(globalThis, { window: target })
    try {
      storeLicenseChoice(false, memoryStorage())
      storeLicenseChoice(true, memoryStorage())
    } finally {
      delete (globalThis as Record<string, unknown>).window
    }
    assert.deepEqual(heard, ['nirmal:license-change', 'nirmal:license-change'])
    assert.equal(LICENSE_CHANGE_EVENT, 'nirmal:license-change')
  })

  it('reports a stalled write as not recorded once the ten second timeout passes', async () => {
    mock.timers.enable({ apis: ['setTimeout'] })
    try {
      let signal: AbortSignal | undefined
      const stalled = ((_url: string, init?: RequestInit) => new Promise<Response>((_resolve, reject) => {
        signal = init?.signal ?? undefined
        signal?.addEventListener('abort', () => reject(new Error('aborted')))
      })) as typeof fetch
      const pending = pushLicenseChoice('http://127.0.0.1:1', {}, stalled, memoryStorage())
      mock.timers.tick(LICENSE_PUSH_TIMEOUT_MS - 1)
      assert.equal(signal?.aborted, false)
      mock.timers.tick(1)
      assert.equal(await pending, false)
      assert.equal(signal?.aborted, true)
    } finally {
      mock.timers.reset()
    }
  })

  it('does not abort a write that completed in time', async () => {
    mock.timers.enable({ apis: ['setTimeout'] })
    try {
      let signal: AbortSignal | undefined
      const quick = ((_url: string, init?: RequestInit) => {
        signal = init?.signal ?? undefined
        return Promise.resolve(new Response('{}', { status: 200 }))
      }) as typeof fetch
      assert.equal(await pushLicenseChoice('http://127.0.0.1:1', {}, quick, memoryStorage()), true)
      mock.timers.tick(LICENSE_PUSH_TIMEOUT_MS)
      assert.equal(signal?.aborted, false)
    } finally {
      mock.timers.reset()
    }
  })

  it('has the deck hook listen for the same-tab change and clean the listener up', () => {
    const src = readSource('src/deck/deckModel.tsx')
    assert.match(src, /window\.addEventListener\(LICENSE_CHANGE_EVENT, refresh\)/)
    assert.match(src, /window\.removeEventListener\(LICENSE_CHANGE_EVENT, refresh\)/)
  })
})

describe('Still-image V2 requests carry the deck settings', () => {
  it('maps restoration, blur, upscale, face reference, fidelity, and enabled LoRAs onto the request', () => {
    queue.queueStore.setState({
      workflowMode: 'deblur',
      restoration: { ...queue.INITIAL_QUEUE_STATE.restoration, model_id: 'kiyo-v4', blur_backend: 'restormer_motion' },
      upscale: { ...queue.INITIAL_QUEUE_STATE.upscale, model_id: 'fast.span', scale: { kind: 'factor', value: 2 } },
      faceIdentity: {
        ...queue.INITIAL_QUEUE_STATE.faceIdentity,
        face_enhancement_enabled: true,
        reference_face_path: 'F:\\Faces\\ref.png',
        fidelity: 0.5,
      },
      loraModules: [
        { path: 'F:\\Lora\\on.safetensors', strength: 0.8, enabled: true },
        { path: 'F:\\Lora\\off.safetensors', strength: 0.8, enabled: false },
      ],
    })
    assert.deepEqual(submit.stillImageSettings(queue.queueStore.getState()), {
      restoration_model_id: 'kiyo-v4',
      blur_rescue_enabled: true,
      blur_backend: 'restormer_motion',
      upscale_enabled: false,
      upscale_model_id: 'fast.span',
      scale_factor: 2,
      reference_face_path: 'F:\\Faces\\ref.png',
      face_fidelity: 0.5,
      lora_modules: [{ path: 'F:\\Lora\\on.safetensors', strength: 0.8, enabled: true }],
    })
  })

  it('turns blur and chained upscale off outside their workflows, and drops the face reference while face work is off', () => {
    queue.queueStore.setState({
      workflowMode: 'demosaic',
      restoration: { ...queue.INITIAL_QUEUE_STATE.restoration, blur_backend: 'restormer_defocus' },
      faceIdentity: { ...queue.INITIAL_QUEUE_STATE.faceIdentity, reference_face_path: 'F:\\Faces\\ref.png' },
    })
    const settings = submit.stillImageSettings(queue.queueStore.getState())
    assert.equal(settings.blur_rescue_enabled, false)
    assert.equal(settings.blur_backend, 'off')
    assert.equal(settings.upscale_enabled, false)
    assert.equal(settings.reference_face_path, null)

    queue.queueStore.setState({ workflowMode: 'upscale' })
    assert.equal(submit.stillImageSettings(queue.queueStore.getState()).upscale_enabled, true)
  })

  it('maps an off blur backend to auto for deblur, as the batch builder does', () => {
    queue.queueStore.setState({
      workflowMode: 'deblur',
      restoration: { ...queue.INITIAL_QUEUE_STATE.restoration, blur_backend: 'off' },
    })
    assert.equal(submit.stillImageSettings(queue.queueStore.getState()).blur_backend, 'auto')
  })

  it('sends those settings in the image restore request the core receives', async () => {
    const sent: Array<{ url: string; body: Record<string, unknown> }> = []
    const fetchImpl = (async (input: unknown, init?: RequestInit) => {
      const url = String(input)
      sent.push({ url, body: JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown> })
      const body = url.endsWith('/api/v2/restore/image') ? '{"job_id":"still-1"}' : '{}'
      return new Response(body, { status: 200, headers: { 'Content-Type': 'application/json' } })
    }) as typeof fetch

    stage.stageStore.setState({ mediaBin: [still], activeMedia: still })
    queue.queueStore.setState({
      ...queue.INITIAL_QUEUE_STATE,
      workflowMode: 'deblur',
      output: { ...queue.INITIAL_QUEUE_STATE.output, output_root: 'F:\\Output' },
    })

    const result = await submit.submitDeck(CONNECTED, 'now', fetchImpl)
    assert.deepEqual(result, { ok: true, message: 'Image restored.' })
    const restore = sent.find((entry) => entry.url.endsWith('/api/v2/restore/image'))
    assert.ok(restore, 'the image restore route must be called')
    assert.equal(restore.body.restoration_model_id, queue.INITIAL_QUEUE_STATE.restoration.model_id)
    assert.equal(restore.body.blur_rescue_enabled, true)
    assert.equal(restore.body.upscale_model_id, queue.INITIAL_QUEUE_STATE.upscale.model_id)
    assert.equal(restore.body.scale_factor, 4)
    assert.equal(restore.body.face_fidelity, 0.7)
  })
})

describe('package.json test script', () => {
  it('registers the wave 2 and wave 3 suites', () => {
    const scripts = (JSON.parse(readSource('package.json')) as { scripts: Record<string, string> }).scripts
    assert.match(scripts.test ?? '', /tests\/wave2FrontendIntegrationFixes\.test\.ts/)
    assert.match(scripts.test ?? '', /tests\/wave3StudioPolishFixes\.test\.ts/)
  })
})
