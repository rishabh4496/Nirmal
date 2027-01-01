import assert from 'node:assert/strict'
import { createElement, isValidElement, type ReactNode } from 'react'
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

function findButton(node: ReactNode, label: string): { onClick?: () => void } | null {
  if (Array.isArray(node)) {
    for (const child of node) {
      const match = findButton(child, label)
      if (match) return match
    }
    return null
  }
  if (!isValidElement(node)) return null

  const props = node.props as { children?: ReactNode; onClick?: () => void }
  if (node.type === 'button' && props.children === label) return props
  return findButton(props.children, label)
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

function makeBootstrapStatus(overrides: Partial<{
  supported: boolean
  ready_for_processing: boolean
  installing: boolean
  active_component: string | null
  installed: Record<string, boolean>
}> = {}) {
  const installed = overrides.installed ?? {}
  const components = [
    { id: 'uv_python', label: 'uv & Python 3.12', installed: Boolean(installed.uv_python), version: null, path: null, detail: '' },
    { id: 'ffmpeg', label: 'FFmpeg & ffprobe', installed: Boolean(installed.ffmpeg), version: null, path: null, detail: '' },
    { id: 'ai_stack', label: 'Core AI / GPU Stack', installed: Boolean(installed.ai_stack), version: null, path: null, detail: '' },
    { id: 'ltx_worker', label: 'LTX Worker', installed: Boolean(installed.ltx_worker), version: null, path: null, detail: '' },
  ]
  const ready = overrides.ready_for_processing ?? (
    Boolean(installed.uv_python) && Boolean(installed.ffmpeg) && Boolean(installed.ai_stack)
  )
  return {
    supported: overrides.supported ?? true,
    ready_for_processing: ready,
    installing: overrides.installing ?? false,
    active_component: overrides.active_component ?? null,
    components,
  }
}

function makeCapabilitiesWithGpu(
  gpus: Array<{ name: string }>,
  options: { gpuProbeAvailable?: boolean; nvenc?: string[]; hwaccels?: string[] } = {},
): CapabilitiesProbe {
  const component = { implemented: true, v2_bound: true, ready: false, reason_code: null, reason: null }
  return {
    state: 'loaded',
    value: {
      protocol_version: 2,
      host: { platform: 'windows', python: 'python.exe' },
      gpu_probe: { available: options.gpuProbeAvailable ?? gpus.length > 0, reason: null },
      gpus: gpus.map((g, i) => ({
        index: i,
        name: g.name,
        vram_total_bytes: null,
        vram_free_bytes: null,
        driver_version: null,
      })),
      media_tools: {
        ffmpeg: { available: false, path: null, version: null, reason: null },
        ffprobe: { available: false, path: null, version: null, reason: null },
        ffmpeg_features: {
          hwaccels: options.hwaccels ?? [],
          video_encoders: [],
          nvenc_encoders: options.nvenc ?? [],
          verified: false,
        },
      },
      pipeline: {
        available: false,
        reason_code: null,
        reason: null,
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
        blocking_components: [],
      },
    },
  }
}

describe('First-launch standalone bootstrap decision helpers', () => {
  it('detects NVIDIA CUDA GPUs from capabilities or WebGL renderer without guessing blindly', async () => {
    await withStudioServer(async (server) => {
      const { detectNvidiaCudaGpu, resolveAutoComputeProfile } = await server.ssrLoadModule('/src/components/RuntimeSetupCard.tsx')

      const capNvidia = detectNvidiaCudaGpu(makeCapabilitiesWithGpu([{ name: 'NVIDIA GeForce RTX 4070' }]), null)
      assert.equal(capNvidia.detected, true)
      assert.equal(capNvidia.source, 'capabilities')
      assert.equal(capNvidia.gpuName, 'NVIDIA GeForce RTX 4070')
      assert.equal(resolveAutoComputeProfile(capNvidia), 'cuda')

      const capAmd = detectNvidiaCudaGpu(makeCapabilitiesWithGpu([{ name: 'AMD Radeon RX 7800 XT' }]), 'ANGLE (NVIDIA, RTX 4070)')
      assert.equal(capAmd.detected, false)
      assert.equal(capAmd.source, 'capabilities')
      assert.equal(resolveAutoComputeProfile(capAmd), 'cpu')

      const capNoGpu = detectNvidiaCudaGpu(makeCapabilitiesWithGpu([], { gpuProbeAvailable: false }), null)
      assert.equal(capNoGpu.detected, false)
      assert.equal(capNoGpu.source, 'capabilities')
      assert.equal(resolveAutoComputeProfile(capNoGpu), 'cpu')

      const capNvencOnly = detectNvidiaCudaGpu(
        makeCapabilitiesWithGpu([], { gpuProbeAvailable: true, nvenc: ['h264_nvenc'] }),
        null,
      )
      assert.equal(capNvencOnly.detected, true)
      assert.equal(capNvencOnly.source, 'capabilities')

      const webglNvidia = detectNvidiaCudaGpu(undefined, 'ANGLE (NVIDIA, NVIDIA GeForce RTX 3060 Direct3D11 vs_5_0 ps_5_0)')
      assert.equal(webglNvidia.detected, true)
      assert.equal(webglNvidia.source, 'webgl')
      assert.equal(resolveAutoComputeProfile(webglNvidia), 'cuda')

      const webglIntel = detectNvidiaCudaGpu(undefined, 'ANGLE (Intel, Intel(R) UHD Graphics 770 Direct3D11)')
      assert.equal(webglIntel.detected, false)
      assert.equal(webglIntel.source, 'webgl')
      // Do not downgrade ai_stack to CPU solely from WebGL (hybrid laptops may expose iGPU to WebGL)
      assert.equal(resolveAutoComputeProfile(webglIntel), 'cuda')

      const unknown = detectNvidiaCudaGpu(undefined, null)
      assert.equal(unknown.detected, false)
      assert.equal(unknown.source, 'unknown')
      assert.equal(resolveAutoComputeProfile(unknown), 'cuda')
    })
  })

  it('builds the ordered install plan and includes ltx_worker only when an NVIDIA CUDA GPU is present', async () => {
    await withStudioServer(async (server) => {
      const { buildBootstrapInstallPlan, estimatePlanDownload } = await server.ssrLoadModule('/src/components/RuntimeSetupCard.tsx')

      const emptyStatus = makeBootstrapStatus()
      assert.deepEqual(
        buildBootstrapInstallPlan(emptyStatus, { hasNvidiaCudaGpu: false, profile: 'cuda' }),
        ['uv_python', 'ffmpeg', 'ai_stack'],
      )
      assert.deepEqual(
        buildBootstrapInstallPlan(emptyStatus, { hasNvidiaCudaGpu: true, profile: 'cuda' }),
        ['uv_python', 'ffmpeg', 'ai_stack', 'ltx_worker'],
      )
      assert.deepEqual(
        buildBootstrapInstallPlan(emptyStatus, { hasNvidiaCudaGpu: true, profile: 'cpu' }),
        ['uv_python', 'ffmpeg', 'ai_stack'],
      )

      const partialStatus = makeBootstrapStatus({ installed: { uv_python: true, ai_stack: true } })
      assert.deepEqual(
        buildBootstrapInstallPlan(partialStatus, { hasNvidiaCudaGpu: true, profile: 'cuda' }),
        ['ffmpeg', 'ltx_worker'],
      )

      const withLtxSize = estimatePlanDownload(['uv_python', 'ffmpeg', 'ai_stack', 'ltx_worker'], 'cuda')
      const withoutLtxSize = estimatePlanDownload(['uv_python', 'ffmpeg', 'ai_stack'], 'cuda')
      const cpuSize = estimatePlanDownload(['uv_python', 'ffmpeg', 'ai_stack'], 'cpu')
      assert.ok(withLtxSize.totalBytes > withoutLtxSize.totalBytes)
      assert.ok(withoutLtxSize.totalBytes > cpuSize.totalBytes)
      assert.match(withLtxSize.approxLabel, /^~\d+(\.\d+)?\s*(MB|GB)$/)
      assert.match(cpuSize.approxLabel, /^~\d+(\.\d+)?\s*(MB|GB)$/)
    })
  })

  it('decides auto-start strictly: once per launch, desktop only, never when complete or cancelled', async () => {
    await withStudioServer(async (server) => {
      const { shouldAutoStartBootstrap } = await server.ssrLoadModule('/src/components/RuntimeSetupCard.tsx')

      const missing = makeBootstrapStatus({ installed: { uv_python: true } })
      assert.deepEqual(
        shouldAutoStartBootstrap({
          desktopApp: true,
          status: missing,
          attemptedThisLaunch: false,
          userCancelled: false,
          activeInstall: false,
          hasNvidiaCudaGpu: true,
          profile: 'cuda',
        }),
        {
          shouldStart: true,
          componentsToInstall: ['ffmpeg', 'ai_stack', 'ltx_worker'],
          reason: 'missing-required',
        },
      )

      assert.deepEqual(
        shouldAutoStartBootstrap({
          desktopApp: false,
          status: missing,
          attemptedThisLaunch: false,
          userCancelled: false,
          activeInstall: false,
          hasNvidiaCudaGpu: false,
          profile: 'cuda',
        }),
        { shouldStart: false, componentsToInstall: [], reason: 'not-desktop' },
      )

      assert.equal(
        shouldAutoStartBootstrap({
          desktopApp: true,
          status: null,
          attemptedThisLaunch: false,
          userCancelled: false,
          activeInstall: false,
          hasNvidiaCudaGpu: false,
          profile: 'cuda',
        }).reason,
        'status-unavailable',
      )

      assert.equal(
        shouldAutoStartBootstrap({
          desktopApp: true,
          status: makeBootstrapStatus({ supported: false }),
          attemptedThisLaunch: false,
          userCancelled: false,
          activeInstall: false,
          hasNvidiaCudaGpu: false,
          profile: 'cuda',
        }).reason,
        'unsupported',
      )

      assert.equal(
        shouldAutoStartBootstrap({
          desktopApp: true,
          status: missing,
          attemptedThisLaunch: true,
          userCancelled: false,
          activeInstall: false,
          hasNvidiaCudaGpu: true,
          profile: 'cuda',
        }).reason,
        'already-attempted',
      )

      assert.equal(
        shouldAutoStartBootstrap({
          desktopApp: true,
          status: missing,
          attemptedThisLaunch: false,
          userCancelled: true,
          activeInstall: false,
          hasNvidiaCudaGpu: true,
          profile: 'cuda',
        }).reason,
        'user-cancelled',
      )

      assert.equal(
        shouldAutoStartBootstrap({
          desktopApp: true,
          status: makeBootstrapStatus({ installing: true }),
          attemptedThisLaunch: false,
          userCancelled: false,
          activeInstall: false,
          hasNvidiaCudaGpu: false,
          profile: 'cuda',
        }).reason,
        'already-installing',
      )

      // Required installed -> do NOT auto-start even if optional ltx_worker is missing
      assert.deepEqual(
        shouldAutoStartBootstrap({
          desktopApp: true,
          status: makeBootstrapStatus({ installed: { uv_python: true, ffmpeg: true, ai_stack: true } }),
          attemptedThisLaunch: false,
          userCancelled: false,
          activeInstall: false,
          hasNvidiaCudaGpu: true,
          profile: 'cuda',
        }),
        { shouldStart: false, componentsToInstall: [], reason: 'all-installed' },
      )
    })
  })

  it('tracks per-component progress, failures, and cancellation cleanly', async () => {
    await withStudioServer(async (server) => {
      const {
        applyBootstrapProgressEvent,
        createInitialComponentProgress,
        isCancellationError,
        markComponentPlanOutcome,
      } = await server.ssrLoadModule('/src/components/RuntimeSetupCard.tsx')

      const status = makeBootstrapStatus({ installed: { uv_python: true } })
      let entries = createInitialComponentProgress(['ffmpeg', 'ai_stack', 'ltx_worker'], status, 'cuda')
      assert.equal(entries.length, 3)
      assert.equal(entries[0].id, 'ffmpeg')
      assert.equal(entries[0].state, 'waiting')
      assert.match(entries[0].approxSize, /^~/)
      assert.ok(entries[0].downloadSummary.length > 0)

      entries = applyBootstrapProgressEvent(entries, {
        component: 'ffmpeg',
        stage: 'download',
        percent: 42.6,
        message: 'Downloaded 42 MB of 100 MB.',
        done: false,
        error: null,
      })
      assert.equal(entries[0].state, 'installing')
      assert.equal(entries[0].percent, 43)
      assert.equal(entries[0].stage, 'download')
      assert.equal(entries[0].message, 'Downloaded 42 MB of 100 MB.')
      assert.equal(entries[1].state, 'waiting')

      entries = markComponentPlanOutcome(entries, 'ffmpeg', 'done')
      assert.equal(entries[0].state, 'done')
      assert.equal(entries[0].percent, 100)

      entries = applyBootstrapProgressEvent(entries, {
        component: 'ai_stack',
        stage: 'failed',
        percent: null,
        message: 'pip failed with exit code 1.',
        done: true,
        error: 'Installer subprocess failed with exit code 1.',
      })
      assert.equal(entries[1].state, 'failed')
      assert.equal(entries[1].error, 'Installer subprocess failed with exit code 1.')

      assert.equal(isCancellationError('Installation cancelled by user.'), true)
      assert.equal(isCancellationError(new Error('Installation cancelled by user.')), true)
      assert.equal(isCancellationError('Network timeout'), false)
    })
  })

  it('recovers core connection after setup or honestly reports restart required', async () => {
    await withStudioServer(async (server) => {
      const { recoverCoreConnectionAfterSetup } = await server.ssrLoadModule('/src/components/RuntimeSetupCard.tsx')

      const disconnectedStatus = {
        appName: 'Nirmal Studio',
        appVersion: '1.3.1',
        stage: 'Stage 1',
        protocolVersion: 1,
        coreRuntimePresent: true,
        coreProcessConnected: false,
        processingWorkersReady: false,
        statusMessage: 'Core not running.',
      }
      const connectedStatus = { ...disconnectedStatus, coreProcessConnected: true, statusMessage: 'Connected.' }
      const disconnectedConn = { connected: false, port: null, sessionToken: null, statusMessage: 'Core not running.' }
      const connectedConn = { connected: true, port: 8123, sessionToken: 'tok', statusMessage: 'Connected.' }

      // Case 1: already connected after bootstrap saved runtime_config
      let saveCalls = 0
      const direct = await recoverCoreConnectionAfterSetup({
        loadShellStatus: async () => connectedStatus,
        loadCoreConnection: async () => connectedConn,
        getRuntimeConfig: async () => ({ python_executable: 'C:\\py.exe', weights_roots: [], ltx_worker_python: null }),
        saveRuntimeConfig: async () => { saveCalls += 1; return { config: { python_executable: 'C:\\py.exe', weights_roots: [], ltx_worker_python: null } } },
      })
      assert.equal(direct.outcome, 'connected')
      assert.equal(saveCalls, 0)
      assert.equal(direct.connection.port, 8123)

      // Case 2: disconnected initially, recovers via saveRuntimeConfig restart
      let checkCount = 0
      const recovered = await recoverCoreConnectionAfterSetup({
        loadShellStatus: async () => (checkCount >= 1 ? connectedStatus : disconnectedStatus),
        loadCoreConnection: async () => {
          checkCount += 1
          return checkCount >= 2 ? connectedConn : disconnectedConn
        },
        getRuntimeConfig: async () => ({ python_executable: 'C:\\py.exe', weights_roots: [], ltx_worker_python: null }),
        saveRuntimeConfig: async () => { saveCalls += 1; return { config: { python_executable: 'C:\\py.exe', weights_roots: [], ltx_worker_python: null } } },
      })
      assert.equal(recovered.outcome, 'connected')
      assert.equal(saveCalls, 1)

      // Case 3: still disconnected after restart attempt -> honest restart-required outcome
      const failed = await recoverCoreConnectionAfterSetup({
        loadShellStatus: async () => disconnectedStatus,
        loadCoreConnection: async () => disconnectedConn,
        getRuntimeConfig: async () => ({ python_executable: null, weights_roots: [], ltx_worker_python: null }),
        saveRuntimeConfig: async () => { throw new Error('Python executable missing.') },
      })
      assert.equal(failed.outcome, 'restart-required')
      assert.match(failed.message, /restart/i)
      assert.match(failed.detail ?? '', /Python executable missing/i)
    })
  })

  it('persists and clears user cancellation preference safely', async () => {
    await withStudioServer(async (server) => {
      const { readBootstrapCancelledPreference, writeBootstrapCancelledPreference } = await server.ssrLoadModule('/src/components/RuntimeSetupCard.tsx')
      const store = new Map<string, string>()
      const storage = {
        getItem: (key: string) => store.get(key) ?? null,
        setItem: (key: string, value: string) => { store.set(key, value) },
        removeItem: (key: string) => { store.delete(key) },
      }
      assert.equal(readBootstrapCancelledPreference(storage), false)
      writeBootstrapCancelledPreference(true, storage)
      assert.equal(readBootstrapCancelledPreference(storage), true)
      writeBootstrapCancelledPreference(false, storage)
      assert.equal(readBootstrapCancelledPreference(storage), false)
    })
  })

  it('renders FirstLaunchSetupBanner with per-component progress, sizes, cancel, and retry on error', async () => {
    await withStudioServer(async (server) => {
      const { FirstLaunchSetupBanner } = await server.ssrLoadModule('/src/components/RuntimeSetupCard.tsx')

      // Hidden when everything is installed and idle
      const hiddenHtml = renderToStaticMarkup(createElement(FirstLaunchSetupBanner, {
        desktopApp: true,
        supported: true,
        phase: 'idle',
        components: [],
        missingRequiredCount: 0,
        profile: 'cuda',
        hasNvidiaCudaGpu: false,
        gpuName: null,
        error: null,
        recoveryMessage: null,
        recoveryDetail: null,
        onCancel: () => {},
        onRetry: () => {},
        onStart: () => {},
        onOpenSystem: () => {},
        onChooseModels: () => {},
        onDismiss: () => {},
      }))
      assert.equal(hiddenHtml, '')

      // Visible while installing with sizes, metered note, per-component progress, and Cancel
      const installingHtml = renderToStaticMarkup(createElement(FirstLaunchSetupBanner, {
        desktopApp: true,
        supported: true,
        phase: 'installing',
        components: [
          { id: 'uv_python', label: 'uv & Python 3.12', state: 'done', percent: 100, stage: 'complete', message: 'Ready', error: null, downloadSummary: 'uv archive & Python 3.12 runtime', approxSize: '~50 MB', estimatedBytes: 50_000_000 },
          { id: 'ai_stack', label: 'Core AI / GPU Stack', state: 'installing', percent: 64, stage: 'packages', message: 'Installing torch==2.14.0+cu130', error: null, downloadSummary: 'PyTorch CUDA, RF-DETR, Spandrel, Faster-Whisper, ONNX', approxSize: '~3.8 GB', estimatedBytes: 3_800_000_000 },
        ],
        missingRequiredCount: 1,
        profile: 'cuda',
        hasNvidiaCudaGpu: true,
        gpuName: 'NVIDIA GeForce RTX 4070',
        error: null,
        recoveryMessage: null,
        recoveryDetail: null,
        onCancel: () => {},
        onRetry: () => {},
        onStart: () => {},
        onOpenSystem: () => {},
        onChooseModels: () => {},
        onDismiss: () => {},
      }))
      assert.match(installingHtml, /Setting up Nirmal Studio/i)
      assert.match(installingHtml, /~50 MB/)
      assert.match(installingHtml, /~3\.8 GB/)
      assert.match(installingHtml, /64%/)
      assert.match(installingHtml, /Cancel/)
      assert.match(installingHtml, /metered/i)
      assert.match(installingHtml, /torch==2\.14\.0\+cu130/)
      assert.doesNotMatch(installingHtml, /Choose Models &amp; Downloads/)

      let chooseModelsClicks = 0
      const completeBanner = FirstLaunchSetupBanner({
        desktopApp: true,
        supported: true,
        phase: 'complete',
        components: [],
        missingRequiredCount: 0,
        profile: 'cuda',
        hasNvidiaCudaGpu: false,
        gpuName: null,
        error: null,
        recoveryMessage: 'All required components are installed and the core runtime is connected.',
        recoveryDetail: null,
        onCancel: () => {},
        onRetry: () => {},
        onStart: () => {},
        onOpenSystem: () => {},
        onChooseModels: () => { chooseModelsClicks += 1 },
        onDismiss: () => {},
      })
      const completeHtml = renderToStaticMarkup(completeBanner)
      assert.match(completeHtml, /Nirmal Studio is ready/)
      assert.match(completeHtml, /Choose Models &amp; Downloads/)
      assert.equal(chooseModelsClicks, 0, 'rendering completion must not navigate automatically')
      const chooseModelsButton = findButton(completeBanner, 'Choose Models & Downloads')
      assert.ok(chooseModelsButton)
      chooseModelsButton.onClick?.()
      assert.equal(chooseModelsClicks, 1, 'only the explicit completion action should invoke navigation')

      // Visible on failure with the real error and Retry + Cancel buttons
      const failedHtml = renderToStaticMarkup(createElement(FirstLaunchSetupBanner, {
        desktopApp: true,
        supported: true,
        phase: 'failed',
        components: [
          { id: 'ffmpeg', label: 'FFmpeg & ffprobe', state: 'failed', percent: null, stage: 'download', message: 'Archive server returned HTTP 503.', error: 'Archive server returned HTTP 503.', downloadSummary: 'FFmpeg essentials ZIP', approxSize: '~100 MB', estimatedBytes: 100_000_000 },
        ],
        missingRequiredCount: 1,
        profile: 'cuda',
        hasNvidiaCudaGpu: false,
        gpuName: null,
        error: 'Archive server returned HTTP 503.',
        recoveryMessage: null,
        recoveryDetail: null,
        onCancel: () => {},
        onRetry: () => {},
        onStart: () => {},
        onOpenSystem: () => {},
        onChooseModels: () => {},
        onDismiss: () => {},
      }))
      assert.match(failedHtml, /Archive server returned HTTP 503\./)
      assert.match(failedHtml, /Retry/)

      // Visible when restart is required after setup completes
      const restartHtml = renderToStaticMarkup(createElement(FirstLaunchSetupBanner, {
        desktopApp: true,
        supported: true,
        phase: 'restart-required',
        components: [],
        missingRequiredCount: 0,
        profile: 'cuda',
        hasNvidiaCudaGpu: false,
        gpuName: null,
        error: null,
        recoveryMessage: 'Setup finished, but the core runtime did not reconnect automatically. Restart Nirmal Studio to connect.',
        recoveryDetail: 'Core exited unexpectedly.',
        onCancel: () => {},
        onRetry: () => {},
        onStart: () => {},
        onOpenSystem: () => {},
        onChooseModels: () => {},
        onDismiss: () => {},
      }))
      assert.match(restartHtml, /Restart Nirmal Studio/i)
      assert.match(restartHtml, /Core exited unexpectedly\./)
    })
  })
})
