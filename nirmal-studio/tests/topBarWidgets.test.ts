import assert from 'node:assert/strict'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, it } from 'node:test'
import { createServer } from 'vite'

const connectedCore = {
  connected: true,
  port: 43127,
  sessionToken: 'test-session-token',
  statusMessage: 'Connected',
}
const disconnectedCore = {
  connected: false,
  port: null,
  sessionToken: null,
  statusMessage: 'The desktop core runtime is not connected.',
}

async function withStudioServer<T>(fn: (server: Awaited<ReturnType<typeof createServer>>) => Promise<T>): Promise<T> {
  const server = await createServer({
    root: new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1'),
    logLevel: 'silent',
    appType: 'custom',
    server: { middlewareMode: true, hmr: false, ws: false },
  })
  try {
    return await fn(server)
  } finally {
    await server.close()
  }
}

function jsonResponse(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

describe('Studio icon kit', () => {
  it('renders each icon as an aria-hidden monochrome SVG without emoji glyphs', async () => {
    await withStudioServer(async (server) => {
      const icons = await server.ssrLoadModule('/src/components/StudioIcons.tsx')
      const names = [
        'IconSun', 'IconMoon', 'IconSliders', 'IconUpload', 'IconFolder', 'IconGpu', 'IconCpu', 'IconLayers',
        'IconPlay', 'IconPause', 'IconStepBack', 'IconStepForward', 'IconSpark', 'IconBolt', 'IconSplit', 'IconCheck',
        'IconAlert', 'IconRefresh', 'IconDownload', 'IconTrash', 'IconX', 'IconChevronDown', 'IconFilm', 'IconSubtitles',
        'IconWand', 'IconShield', 'IconQueue', 'IconScan', 'IconStudio', 'IconSettings', 'IconLink',
      ]
      const markup = names.map((name) => renderToStaticMarkup(createElement(icons[name], { size: 22, className: 'test-icon' })))
      assert.equal(markup.length, 31)
      for (const svg of markup) {
        assert.match(svg, /^<svg aria-hidden="true" class="test-icon" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1\.75"/)
      }
      assert.doesNotMatch(markup.join(''), /[\u{1F000}-\u{1FAFF}]/u)
    })
  })
})

describe('Top bar GPU and readiness pill', () => {
  it('keeps offline and setup-needed states truthful and only adds active numeric FPS', async () => {
    await withStudioServer(async (server) => {
      const { TopBarGpuPill, getTopBarGpuLabel } = await server.ssrLoadModule('/src/components/TopBarGpuPill.tsx')
      assert.equal(getTopBarGpuLabel({ connection: disconnectedCore }), 'Core offline')
      const offline = renderToStaticMarkup(createElement(TopBarGpuPill, { connection: disconnectedCore }))
      assert.match(offline, /Core offline/)

      const setupHealth = { http_ready: true, processing_workers_ready: false }
      assert.equal(getTopBarGpuLabel({ connection: connectedCore, health: setupHealth }), 'Core ready · Setup needed')
      const setup = renderToStaticMarkup(createElement(TopBarGpuPill, { connection: connectedCore, health: setupHealth }))
      assert.match(setup, /Setup needed/)
      assert.match(setup, /aria-haspopup="dialog"/)

      assert.equal(getTopBarGpuLabel({
        connection: connectedCore,
        health: { http_ready: true, processing_workers_ready: true },
        activeFps: 23.5,
        isProcessing: false,
      }), 'Core ready')
      assert.equal(getTopBarGpuLabel({
        connection: connectedCore,
        health: { http_ready: true, processing_workers_ready: true },
        activeFps: 23.5,
        isProcessing: true,
      }), 'Core ready · 23.5 fps')
    })
  })

  it('formats only observed GPU VRAM and never renders invented temperature, fan, or utilization values', async () => {
    await withStudioServer(async (server) => {
      const { TopBarGpuPill, getGpuDeviceSnapshot, getTopBarGpuLabel } = await server.ssrLoadModule('/src/components/TopBarGpuPill.tsx')
      const gib = 1024 ** 3
      const gpu = getGpuDeviceSnapshot({
        gpus: [{ name: 'NVIDIA GeForce RTX 3060', vram_total_bytes: 12 * gib, vram_free_bytes: 8 * gib }],
      })
      assert.deepEqual(gpu, { name: 'NVIDIA GeForce RTX 3060', totalBytes: 12 * gib, freeBytes: 8 * gib, usedBytes: 4 * gib })
      assert.equal(getTopBarGpuLabel({
        connection: connectedCore,
        health: { http_ready: true, processing_workers_ready: true },
        gpu,
      }), 'RTX 3060 · 4.0 / 12.0 GB')

      const markup = renderToStaticMarkup(createElement(TopBarGpuPill, {
        connection: connectedCore,
        health: { http_ready: true, processing_workers_ready: true },
        capabilities: { gpus: [{ name: 'NVIDIA GeForce RTX 3060', vram_total_bytes: 12 * gib, vram_free_bytes: 8 * gib }] },
      }))
      assert.match(markup, /RTX 3060 · 4\.0 \/ 12\.0 GB/)
      assert.doesNotMatch(markup, /temperature|fan speed|utilization|% GPU/i)
    })
  })

  it('wires manual preview unload to the existing API helper and reports success or failure', async () => {
    await withStudioServer(async (server) => {
      const { requestPreviewVramUnload } = await server.ssrLoadModule('/src/components/TopBarGpuPill.tsx')
      let capturedUrl = ''
      let capturedInit: RequestInit | undefined
      const success = await requestPreviewVramUnload(connectedCore, (async (input, init) => {
        capturedUrl = String(input)
        capturedInit = init
        return jsonResponse({ unloaded_models: 1, cuda_cache_cleared: true })
      }) as typeof fetch)
      assert.equal(success.ok, true)
      assert.equal(success.released, true)
      assert.equal(success.message, 'VRAM cache cleared.')
      assert.equal(capturedUrl, 'http://127.0.0.1:43127/api/v1/preview/unload')
      assert.equal(capturedInit?.method, 'POST')
      assert.equal((capturedInit?.headers as Record<string, string>).Authorization, 'Bearer test-session-token')

      const failed = await requestPreviewVramUnload(connectedCore, (async () => jsonResponse({ error: { message: 'Core refused unload.' } }, 503)) as typeof fetch)
      assert.equal(failed.ok, false)
      assert.equal(failed.message, 'Core refused unload.')
    })
  })
})

describe('Top bar model status and quick actions', () => {
  it('parses the exact hub item contract and summarizes ready, missing, and downloading models', async () => {
    await withStudioServer(async (server) => {
      const { getModelHubSummary, parseModelHubItems, TopBarModelPopover } = await server.ssrLoadModule('/src/components/TopBarModelPopover.tsx')
      const models = parseModelHubItems({ items: [
        { model_id: 'ready-model', display_name: 'Ready model', ready: true, verified: true, size_label: '10 MB' },
        { model_id: 'missing-model', display_name: 'Missing model', ready: false, verified: false, download_supported: true },
        { model_id: 'download-model', display_name: 'Downloading model', ready: false, download_state: { state: 'downloading', percent: 42 } },
      ] })
      assert.equal(models.length, 3)
      assert.equal(models[0].size_label, '10 MB')
      assert.equal(models[0].verified, true)
      assert.deepEqual(getModelHubSummary(models), { ready: 1, downloading: 1, missing: 1, total: 3 })

      const offline = renderToStaticMarkup(createElement(TopBarModelPopover, { connection: disconnectedCore }))
      assert.match(offline, /Models/)
      assert.doesNotMatch(offline, /Models · \d+\/\d+ ready/)
    })
  })

  it('fails closed when disconnected and sends authenticated hub, download, and cancel requests', async () => {
    await withStudioServer(async (server) => {
      const { cancelModelDownload, fetchModelHub, startModelDownload } = await server.ssrLoadModule('/src/components/TopBarModelPopover.tsx')
      let callCount = 0
      await assert.rejects(fetchModelHub(disconnectedCore, (async () => {
        callCount += 1
        return jsonResponse({ items: [] })
      }) as typeof fetch), /not connected/)
      assert.equal(callCount, 0)

      const calls: Array<{ url: string; init?: RequestInit }> = []
      const fetchStub = (async (input, init) => {
        calls.push({ url: String(input), init })
        return jsonResponse({ items: [{ model_id: 'model one', ready: false }] }, init?.method === 'POST' ? 202 : 200)
      }) as typeof fetch
      const items = await fetchModelHub(connectedCore, fetchStub)
      assert.equal(items[0].model_id, 'model one')
      await startModelDownload(connectedCore, 'model one', fetchStub)
      await cancelModelDownload(connectedCore, 'model one', fetchStub)

      assert.equal(calls[0].url, 'http://127.0.0.1:43127/api/v1/models/hub')
      assert.equal(calls[0].init?.method, undefined)
      assert.equal(calls[0].init?.headers && (calls[0].init.headers as Record<string, string>).Authorization, 'Bearer test-session-token')
      assert.equal(calls[1].url, 'http://127.0.0.1:43127/api/v1/models/model%20one/download')
      assert.equal(calls[1].init?.method, 'POST')
      assert.equal(calls[2].url, 'http://127.0.0.1:43127/api/v1/models/model%20one/download/cancel')
      assert.equal(calls[2].init?.method, 'POST')
    })
  })

  it('wires Kukkiri import and stores a token without echoing it into a result or error', async () => {
    await withStudioServer(async (server) => {
      const { HUGGINGFACE_TOKEN_PATH, importKukkiriFolder, saveHuggingFaceToken } = await server.ssrLoadModule('/src/components/TopBarModelPopover.tsx')
      const calls: Array<{ url: string; init?: RequestInit }> = []
      const fetchStub = (async (input, init) => {
        calls.push({ url: String(input), init })
        return jsonResponse({ summary: { sha256_matched_registry_pins: 4, restoration_ready: true }, configured: true })
      }) as typeof fetch

      const imported = await importKukkiriFolder(connectedCore, 'F:\\models\\kukkiri', fetchStub)
      assert.deepEqual(imported, { matchedPins: 4, restorationReady: true })
      assert.equal(calls[0].url, 'http://127.0.0.1:43127/api/v1/models/import-kukkiri')
      assert.equal(calls[0].init?.method, 'POST')
      assert.deepEqual(JSON.parse(String(calls[0].init?.body)), { root_path: 'F:\\models\\kukkiri' })

      const secret = 'hf_private_value_should_not_be_echoed'
      const savedMessage = await saveHuggingFaceToken(connectedCore, secret, fetchStub)
      assert.equal(calls[1].url, `http://127.0.0.1:43127${HUGGINGFACE_TOKEN_PATH}`)
      assert.equal(HUGGINGFACE_TOKEN_PATH, '/api/v1/credentials/huggingface')
      assert.equal(calls[1].init?.method, 'PUT')
      assert.deepEqual(JSON.parse(String(calls[1].init?.body)), { token: secret })
      assert.doesNotMatch(savedMessage, new RegExp(secret))

      const failure = await saveHuggingFaceToken(connectedCore, secret, (async () => jsonResponse({ error: { message: `Could not use ${secret}` } }, 500)) as typeof fetch)
        .then(() => '')
        .catch((error: Error) => error.message)
      assert.doesNotMatch(failure, new RegExp(secret))
    })
  })
})
