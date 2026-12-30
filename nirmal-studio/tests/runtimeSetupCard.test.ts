import assert from 'node:assert/strict'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, it } from 'node:test'
import { createServer } from 'vite'
import type { CapabilitiesProbe } from '../src/components/upscale/subtitleWorkflow.ts'
import type { RuntimeConfigSnapshot } from '../src/components/RuntimeSetupCard.tsx'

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

function makeCapabilities(ready = true): CapabilitiesProbe {
  const component = { implemented: true, v2_bound: true, ready, reason_code: null, reason: null }
  return {
    state: 'loaded',
    value: {
      protocol_version: 2,
      host: { platform: 'windows', python: 'F:\\Nirmal\\.venv\\Scripts\\python.exe' },
      gpu_probe: { available: ready, reason: null },
      gpus: [],
      media_tools: {
        ffmpeg: { available: true, path: 'D:\\ffmpeg\\bin\\ffmpeg.exe', version: 'ffmpeg 2026.05' , reason: null },
        ffprobe: { available: true, path: 'D:\\ffmpeg\\bin\\ffprobe.exe', version: 'ffprobe 2026.05', reason: null },
        ffmpeg_features: { hwaccels: ['cuda'], video_encoders: ['h264_nvenc'], nvenc_encoders: ['h264_nvenc'], verified: true },
      },
      pipeline: {
        available: ready,
        reason_code: ready ? null : 'pipeline_not_ready',
        reason: ready ? null : 'One or more components are not ready.',
        components: {
          scanner: component,
          restore: component,
          upscale: component,
          verifier: component,
          ltx_worker: component,
          executor: component,
          subtitles: component,
          muxer: component,
          scheduler: component,
        },
        blocking_components: ready ? [] : ['scheduler'],
      },
    },
  }
}

const configuredRuntime: RuntimeConfigSnapshot = {
  python_executable: 'F:\\Nirmal\\.venv\\Scripts\\python.exe',
  weights_roots: ['F:\\Nirmal\\nirmal-core\\models'],
  ltx_worker_python: 'F:\\kukkiri\\python.exe',
}

describe('RuntimeSetupCard readiness and desktop bridge', () => {
  it('keeps runtime config commands behind the desktop-shell guard', async () => {
    await withStudioServer(async (server) => {
      const module = await server.ssrLoadModule('/src/components/RuntimeSetupCard.tsx')

      await assert.rejects(module.getRuntimeConfig(), /desktop app/i)
      await assert.rejects(module.saveRuntimeConfig(configuredRuntime), /desktop app/i)
      await assert.rejects(module.resetRuntimeConfig(), /desktop app/i)
    })
  })

  it('shows desktop-required, base-mode, and connected readiness honestly', async () => {
    await withStudioServer(async (server) => {
      const { getRuntimeReadiness } = await server.ssrLoadModule('/src/components/RuntimeSetupCard.tsx')

      assert.deepEqual(getRuntimeReadiness(false, configuredRuntime, makeCapabilities()), {
        kind: 'desktop-required',
        label: 'Desktop App Required',
      })
      assert.deepEqual(getRuntimeReadiness(true, null, makeCapabilities()), {
        kind: 'base-mode',
        label: 'Base Mode — Connect CUDA Python & Models to enable GPU processing',
      })
      assert.equal(getRuntimeReadiness(true, configuredRuntime, makeCapabilities()).label, 'GPU Engine Connected')
      assert.equal(getRuntimeReadiness(true, configuredRuntime, makeCapabilities(false)).kind, 'base-mode')
      assert.equal(getRuntimeReadiness(true, { ...configuredRuntime, weights_roots: [] }, makeCapabilities()).kind, 'base-mode')
      assert.equal(getRuntimeReadiness(true, { ...configuredRuntime, python_executable: '  ' }, makeCapabilities()).kind, 'base-mode')
    })
  })

  it('renders helpful local path placeholders and keeps diagnostics collapsed', async () => {
    await withStudioServer(async (server) => {
      const { default: RuntimeSetupCard } = await server.ssrLoadModule('/src/components/RuntimeSetupCard.tsx')
      const html = renderToStaticMarkup(createElement(RuntimeSetupCard))

      assert.match(html, /Desktop App Required/)
      assert.ok(html.includes(String.raw`F:\Nirmal\.venv\Scripts\python.exe`))
      assert.ok(html.includes(String.raw`F:\Nirmal\nirmal-core\models`))
      assert.ok(html.includes(String.raw`F:\kukkiri\models`))
      assert.match(html, /Save &amp; Restart Core/)
      assert.match(html, /Reset to Default/)
      assert.match(html, /<details class="pro-diagnostics-disclosure runtime-setup-card__details">/)
      assert.doesNotMatch(html, /<details[^>]*\sopen(?:="")?>/)
    })
  })

  it('puts all nine engine components, FFmpeg versions, and saved paths inside diagnostics', async () => {
    await withStudioServer(async (server) => {
      const { default: RuntimeSetupCard, RUNTIME_COMPONENT_NAMES } = await server.ssrLoadModule('/src/components/RuntimeSetupCard.tsx')
      const html = renderToStaticMarkup(createElement(RuntimeSetupCard, { capabilities: makeCapabilities() }))
      const details = html.match(/<details class="pro-diagnostics-disclosure runtime-setup-card__details">([\s\S]*?)<\/details>/)?.[1]

      assert.ok(details)
      for (const component of RUNTIME_COMPONENT_NAMES) assert.match(details, new RegExp(`<strong>${component}<\\/strong>`))
      assert.match(details, /ffmpeg 2026\.05/)
      assert.match(details, /ffprobe 2026\.05/)
      assert.match(details, /Saved runtime paths/)
      assert.match(details, /GPU probe: available/)
      assert.match(html, /Desktop App Required/)
    })
  })

  it('keeps failed capabilities detail in the collapsed developer drawer', async () => {
    await withStudioServer(async (server) => {
      const { default: RuntimeSetupCard } = await server.ssrLoadModule('/src/components/RuntimeSetupCard.tsx')
      const capabilities: CapabilitiesProbe = { state: 'failed', message: 'probe failed: ENGINE_SECRET_CODE' }
      const html = renderToStaticMarkup(createElement(RuntimeSetupCard, { capabilities }))
      const detailsIndex = html.indexOf('<details class="pro-diagnostics-disclosure runtime-setup-card__details">')

      assert.ok(detailsIndex >= 0)
      assert.equal(html.includes('ENGINE_SECRET_CODE') && html.indexOf('ENGINE_SECRET_CODE') > detailsIndex, true)
      assert.match(html, /Desktop App Required/)
    })
  })
})
