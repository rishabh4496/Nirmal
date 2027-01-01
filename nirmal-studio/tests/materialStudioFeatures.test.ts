import assert from 'node:assert/strict'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, it } from 'node:test'
import { createServer } from 'vite'

async function withStudioServer<T>(
  fn: (server: Awaited<ReturnType<typeof createServer>>) => Promise<T>,
): Promise<T> {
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

describe('AdvancedSettingsStudio (6-category Material 3 Expressive suite)', () => {
  it('exposes all 6 categories and verified defaults', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/AdvancedSettingsStudio.tsx')
      const {
        ADVANCED_SETTINGS_CATEGORIES,
        DEFAULT_ADVANCED_CONFIG,
        PRESET_CARDS,
      } = mod

      assert.deepEqual(
        ADVANCED_SETTINGS_CATEGORIES.map((c: { id: string }) => c.id),
        ['detection', 'demosaic', 'upscale', 'subtitles', 'verify', 'hardware'],
      )
      assert.equal(PRESET_CARDS.length, 6)
      assert.equal(DEFAULT_ADVANCED_CONFIG.coarseStride, 6)
      assert.equal(DEFAULT_ADVANCED_CONFIG.minAreaPercent, 2)
      assert.equal(DEFAULT_ADVANCED_CONFIG.gapBridgeFrames, 18)
      assert.equal(DEFAULT_ADVANCED_CONFIG.contextPaddingFrames, 12)
      assert.equal(DEFAULT_ADVANCED_CONFIG.ltxStrength, 1.05)
      assert.equal(DEFAULT_ADVANCED_CONFIG.tailReflectPadFrames, 8)
      assert.equal(DEFAULT_ADVANCED_CONFIG.maxAutoRetries, 2)
      assert.equal(DEFAULT_ADVANCED_CONFIG.autoPause3dDuringCuda, true)
    })
  })

  it('renders every category panel cleanly with Material 3 switches, sliders, and theme vars', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/AdvancedSettingsStudio.tsx')
      const { AdvancedSettingsStudio } = mod

      const expectedPanels: Array<{ id: string; markers: string[] }> = [
        {
          id: 'detection',
          markers: [
            'RF-DETR Seg Medium v2',
            'Block-Mosaic Sensitivity',
            'Prior-Demosaic Blur Sensitivity',
            'Coarse Stride',
            'Minimum Mosaic Area',
            'Gap-Bridge Frames',
            'Context Padding',
            'Hard-Cut Threshold',
            'Respect Hard Scene Cuts',
            'Face-Protection Guard',
            'Restore Even If Video Looks Uncensored',
          ],
        },
        {
          id: 'demosaic',
          markers: [
            'kiyo-ltx-v1.2',
            'open-jasna-ltx',
            'seedvr2-3b',
            'flashvsr-plus',
            'ltx-2.5-ic-loras',
            'kiyo-v4',
            'LTX Strength',
            'Auto-Guided Re-Anchor + LTX',
            'Direct Diffusion Refine',
            'Max-Photorealism 2-Stage',
            'TeaCache Acceleration',
            'TeaCache Threshold',
            'FP8 Ada',
            'INT8 Block-Offload',
            'NF4 Ultra-Low VRAM',
            'Window Frames',
            '8-Frame Tail Reflect Padding',
            'Tiled --full-frame Mode',
            'Feathered Seam Width',
          ],
        },
        {
          id: 'upscale',
          markers: [
            'Real-ESRGAN x4plus',
            '4xNomosUni SPAN',
            '4x WebPhoto RealPLKSR',
            'SeedVR2-3B',
            'FlashVSR+',
            '4K UHD',
            'Tile Size',
            'Tile Overlap',
            'Temporal Stability',
            'Flow Confidence',
            'Detail Synthesis',
            'Precision',
            'Match Source Film Grain',
          ],
        },
        {
          id: 'subtitles',
          markers: [
            'faster-whisper-small',
            'Inference Device',
            'Auto-Translate Non-English to English',
            'Skip If Embedded Subtitles Exist',
            'Output Container',
            'Beam Size',
            'Voice Activity Detection (VAD) Filter',
            'Bit-Exact Audio &amp; Chapters Passthrough',
          ],
        },
        {
          id: 'verify',
          markers: [
            'Residual Mosaic Confidence Fail Threshold',
            'Anti-Repeat Min Sharpness Gain',
            'Temporal Optical-Flow Flicker Gate',
            'Seam Luminance Continuity Check',
            'Max Auto-Escalation Retries',
            'Flag Borderline Spans on Timeline',
          ],
        },
        {
          id: 'hardware',
          markers: [
            'Single RTX 4070 12 GB',
            'Single RTX 3060 6 GB Safe',
            'Dual-GPU RTX 4070 + RTX 3060 Work-Stealing',
            'GPU Memory Cap',
            'System RAM Cap',
            'GPU Time Cap',
            'Video Codec',
            'Same as source',
            'Higher archival',
            'Limit to 1080p',
            'Keep &gt;30 fps',
            'VR Video Stereo Mode',
            'Export Patch File',
            'Weights Folder',
            'Output Folder',
            'Non-C: Temp Folder',
            'Post-Job Action',
            'Auto-Pause 3D Visuals During CUDA Processing',
          ],
        },
      ]

      for (const spec of expectedPanels) {
        const html = renderToStaticMarkup(
          createElement(AdvancedSettingsStudio, { initialCategory: spec.id }),
        )
        assert.match(html, /role="tablist"[^>]*aria-label="Advanced settings categories"/)
        assert.match(html, new RegExp(`id="m3-adv-tab-${spec.id}"[^>]*aria-selected="true"`))
        assert.match(html, new RegExp(`id="m3-adv-panel-${spec.id}"[^>]*role="tabpanel"`))
        assert.match(html, /data-nirmal-theme="paper"/)
        assert.match(html, /role="switch"/)
        assert.match(html, /Save Profile/)
        assert.match(html, /Reset Defaults/)
        for (const marker of spec.markers) {
          assert.ok(
            html.includes(marker),
            `expected category "${spec.id}" to include "${marker}"`,
          )
        }
      }
    })
  })
})

describe('ModelHubPanel (11 AI models, search, badges & LoRA stacker)', () => {
  it('renders all 11 AI models with category chips, VRAM badges, search, and LoRA controls', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/ModelHubPanel.tsx')
      const {
        ModelHubPanel,
        BUILTIN_MODEL_CATALOG,
        MODEL_HUB_CATEGORIES,
        getModelDownloadButtonPresentation,
        getModelSourceLinks,
        estimateModelSizeBytes,
        normalizeHubItem,
      } = mod

      assert.equal(BUILTIN_MODEL_CATALOG.length, 11)
      assert.deepEqual(
        MODEL_HUB_CATEGORIES.map((c: { id: string }) => c.id),
        ['all', 'restoration', 'detector', 'upscale', 'subtitle', 'lora'],
      )

      const html = renderToStaticMarkup(
        createElement(ModelHubPanel, {
          coreBaseUrl: null,
          sessionToken: null,
          coreConnected: false,
        }),
      )

      const expectedModelIds = [
        'kiyo-ltx-v1.2',
        'rfdetr-seg-medium',
        'fast.realesrgan-x4plus',
        'fast.span',
        'fast.realplksr',
        'faster-whisper-small',
        'open-jasna-ltx',
        'seedvr2-3b',
        'flashvsr-plus',
        'ltx-2.5-ic-loras',
        'kiyo-v4',
      ]
      for (const id of expectedModelIds) {
        assert.ok(
          html.includes(`data-model-id="${id}"`),
          `expected ModelHubPanel to render model card "${id}"`,
        )
      }

      assert.match(html, /aria-label="Search AI models"/)
      assert.match(html, /First-run model setup/)
      assert.match(html, /Choose models to install/)
      assert.match(html, /Nirmal verified downloads/)
      assert.match(html, /Existing Kukkiri folder/)
      assert.match(html, /Select all/)
      assert.match(html, /Select none/)
      assert.match(html, /Unavailable: verified download pin is not published/)
      assert.match(html, /https:\/\/huggingface\.co\/treehog\/kukkiri/)
      assert.match(html, /https:\/\/huggingface\.co\/Lightricks\/LTX-2\.5/)
      assert.match(html, /Installing models/)
      assert.match(html, /aria-label="Overall model download progress"/)
      assert.match(html, /Kiyo LTX v1\.2 \(Default Generative\) download progress/)
      assert.match(html, /RF-DETR Seg Medium v2 download progress/)
      const withInstallerProgress = renderToStaticMarkup(
        createElement(ModelHubPanel, {
          coreBaseUrl: null,
          sessionToken: null,
          coreConnected: false,
          installerProgressSlot: createElement('div', null, 'Shared installer progress'),
        }),
      )
      assert.match(withInstallerProgress, /data-installer-progress-slot="model-install-queue"/)
      assert.match(withInstallerProgress, /Shared installer progress/)
      assert.match(html, /6 GB Safe/)
      assert.match(html, /12 GB FP8/)
      assert.match(html, /Import from Kukkiri/)
      assert.match(html, /HF_TOKEN Unlock Bar/)
      assert.match(html, /Download &amp; Verify \(SHA-256\)/)
      assert.match(html, /Move .* up/)
      assert.match(html, /Move .* down/)
      assert.match(html, /Remove /)
      assert.match(html, /All \(11\)/)
      assert.match(html, /De-Mosaic \/ LTX/)
      assert.match(html, /Detectors/)
      assert.match(html, /Upscalers/)
      assert.match(html, /Subtitles/)
      assert.match(html, /LoRA/)

      assert.deepEqual(
        getModelDownloadButtonPresentation(
          {
            ready: false,
            verified: true,
            download_supported: true,
            requires_hf_token: false,
            download_state: 'idle',
          },
          false,
        ),
        { label: 'Re-Verify SHA-256', primary: false },
      )
      assert.deepEqual(
        getModelDownloadButtonPresentation(
          {
            ready: false,
            verified: false,
            download_supported: true,
            requires_hf_token: false,
            download_state: 'idle',
          },
          false,
        ),
        { label: 'Download & Verify (SHA-256)', primary: true },
      )
      assert.deepEqual(getModelSourceLinks('open-jasna-ltx'), [
        {
          label: 'ppphhh26/PH-SR-Studio',
          href: 'https://huggingface.co/ppphhh26/PH-SR-Studio',
        },
      ])
      assert.equal(estimateModelSizeBytes({ size_bytes: null, size_label: '197 MB (weights + FP16 ONNX)' }), 197 * 1024 ** 2)
      const specialist = normalizeHubItem({
        model_id: 'codeformer-face',
        category: 'specialist',
        expected_artifacts: [{
          name: 'codeformer.pth',
          expected_bytes: 376637898,
          source_repository: 'sczhou/CodeFormer',
          download_url: 'https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth',
        }],
      })
      assert.equal(specialist.size_bytes, 376637898)
      assert.equal(specialist.size_label, '359 MB')
      assert.deepEqual(specialist.source_links, [
        { label: 'sczhou/CodeFormer', href: 'https://huggingface.co/sczhou/CodeFormer' },
        {
          label: 'Official file: codeformer.pth',
          href: 'https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth',
        },
      ])
    })
  })

  it('waits for each verified download to reach a terminal state and reports failures', async () => {
    await withStudioServer(async (server) => {
      const { waitForDownloadTerminal } = await server.ssrLoadModule('/src/components/ModelHubPanel.tsx')
      const states = [
        { download_state: { state: 'downloading', percent: 23 } },
        { download_state: { state: 'verifying', percent: 100 } },
        { download_state: { state: 'completed', percent: 100 } },
      ]
      const seenStates: string[] = []
      const fetchSequence = (async () => ({
        ok: true,
        status: 200,
        json: async () => states.shift(),
      })) as typeof fetch

      const completed = await waitForDownloadTerminal(
        fetchSequence,
        'http://127.0.0.1:43127',
        'kiyo-v4',
        { Authorization: 'Bearer test' },
        { pollIntervalMs: 0, onState: (state: string) => seenStates.push(state) },
      )
      assert.deepEqual(completed, { state: 'completed', message: 'Download and SHA-256 verification completed.' })
      assert.deepEqual(seenStates, ['downloading', 'verifying'])

      const failedFetch = (async () => ({
        ok: true,
        status: 200,
        json: async () => ({ download_state: { state: 'failed', reason: 'SHA-256 mismatch' } }),
      })) as typeof fetch
      const failed = await waitForDownloadTerminal(
        failedFetch,
        'http://127.0.0.1:43127',
        'kiyo-v4',
        { Authorization: 'Bearer test' },
        { pollIntervalMs: 0 },
      )
      assert.deepEqual(failed, { state: 'failed', message: 'SHA-256 mismatch' })
    })
  })

  it('carries a Model Hub license acceptance into the Cinema job settings', async () => {
    await withStudioServer(async (server) => {
      const { withLicenseAcceptance } = await server.ssrLoadModule('/src/components/ModelHubPanel.tsx')
      const settings = { model_id: 'kiyo-ltx-v1.2', non_commercial_accepted: undefined }

      const accepted = withLicenseAcceptance(settings, true)

      assert.equal(accepted.non_commercial_accepted, true)
      assert.equal(accepted.model_id, 'kiyo-ltx-v1.2')
      assert.equal(withLicenseAcceptance(accepted, true), accepted)
      assert.equal(withLicenseAcceptance(accepted, false).non_commercial_accepted, false)
    })
  })

  it('sends the license body Nirmal Core accepts and offers adoption instead of a re-download', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/ModelHubPanel.tsx')
      const { ModelHubPanel, ltxLicenseAcceptanceBody, modelStatusNote, normalizeHubItem } = mod

      assert.deepEqual(ltxLicenseAcceptanceBody(true), { non_commercial_accepted: true })

      const unadopted = normalizeHubItem({
        model_id: 'kiyo-ltx-v1.2',
        installed: true,
        verified: false,
        ready: false,
        download_supported: true,
        local_path: 'F:\\kukkiri\\models',
        reason: 'discovered_in_unadopted_root',
      })
      const html = renderToStaticMarkup(
        createElement(ModelHubPanel, {
          coreBaseUrl: null,
          sessionToken: null,
          coreConnected: false,
          initialModels: [unadopted],
        }),
      )
      assert.match(html, /Adopt Local Weights/)
      assert.doesNotMatch(html, /Download &amp; Verify/)
      assert.doesNotMatch(html, /discovered_in_unadopted_root/)

      assert.equal(modelStatusNote({ installed: false, ready: false, reason: 'detector_missing' }), null)
      assert.equal(modelStatusNote({ installed: true, ready: true, reason: 'worker_disabled' }), null)
      assert.match(modelStatusNote({ installed: true, ready: false, reason: 'worker_disabled' }), /LTX worker/)
      assert.match(
        modelStatusNote({ installed: false, ready: false, reason: 'diffusion_runtime_not_installed' }),
        /cannot run this model/,
      )
    })
  })

  it('filters models by category and search query', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/ModelHubPanel.tsx')
      const { ModelHubPanel } = mod

      const subtitleHtml = renderToStaticMarkup(
        createElement(ModelHubPanel, {
          coreBaseUrl: null,
          sessionToken: null,
          coreConnected: false,
          initialCategory: 'subtitle',
        }),
      )
      assert.ok(subtitleHtml.includes('data-model-id="faster-whisper-small"'))
      assert.ok(!subtitleHtml.includes('data-model-id="kiyo-ltx-v1.2"'))

      const searchHtml = renderToStaticMarkup(
        createElement(ModelHubPanel, {
          coreBaseUrl: null,
          sessionToken: null,
          coreConnected: false,
          initialSearch: 'SeedVR2',
        }),
      )
      assert.ok(searchHtml.includes('data-model-id="seedvr2-3b"'))
      assert.ok(!searchHtml.includes('data-model-id="kiyo-v4"'))
      assert.match(searchHtml, /Refresh Hub/)
    })
  })

  it('normalizes GET /api/v1/models/hub items including nested download progress and truthful status badges', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/ModelHubPanel.tsx')
      const { BUILTIN_MODEL_CATALOG, normalizeHubItem, getModelStatusBadge } = mod

      const byId = new Map(
        BUILTIN_MODEL_CATALOG.map((item: { model_id: string }) => [item.model_id, item]),
      )

      // Nested `download` object + plural category normalization + UI metadata preservation
      const whisperExisting = byId.get('faster-whisper-small')
      const whisperNormalized = normalizeHubItem(
        {
          model_id: 'faster-whisper-small',
          display_name: 'faster-whisper small',
          category: 'subtitles',
          installed: false,
          verified: false,
          ready: false,
          download_supported: true,
          local_path: null,
          license_id: 'MIT',
          license_label: 'MIT',
          license_status: 'declared_upstream',
          requires_hf_token: false,
          reason_code: 'model_missing',
          reason: 'model_missing',
          download: {
            state: 'downloading',
            bytes_done: 125,
            bytes_total: 500,
          },
        },
        whisperExisting,
      )
      assert.equal(whisperNormalized.category, 'subtitle')
      assert.equal(whisperNormalized.download_state, 'downloading')
      assert.equal(whisperNormalized.download_percent, 25)
      assert.equal(whisperNormalized.download_bytes_done, 125)
      assert.equal(whisperNormalized.download_bytes_total, 500)
      assert.equal(whisperNormalized.vram_badge, whisperExisting.vram_badge)
      assert.equal(whisperNormalized.sha256_badge, whisperExisting.sha256_badge)
      assert.equal(whisperNormalized.size_label, whisperExisting.size_label)
      assert.equal(whisperNormalized.description, whisperExisting.description)
      assert.equal(whisperNormalized.reason_code, 'model_missing')

      // Category normalization for plural aliases
      assert.equal(
        normalizeHubItem({ model_id: 'custom-det', category: 'detectors' }).category,
        'detector',
      )
      assert.equal(
        normalizeHubItem({ model_id: 'custom-up', category: 'upscalers' }).category,
        'upscale',
      )

      // flashvsr-plus: verified bytes on disk, runtime binding still needed
      const flashExisting = byId.get('flashvsr-plus')
      const flashNormalized = normalizeHubItem(
        {
          model_id: 'flashvsr-plus',
          category: 'upscalers',
          installed: true,
          verified: true,
          ready: false,
          local_path: 'F:\\nirmal\\models\\upscale\\flashvsr-plus',
          download_state: {
            state: 'verifying',
            bytes_done: 7300,
            bytes_total: 7300,
            percent: 100,
          },
          reason: 'no_v2_runtime_binding',
        },
        flashExisting,
      )
      assert.equal(flashNormalized.category, 'upscale')
      assert.equal(flashNormalized.installed, true)
      assert.equal(flashNormalized.verified, true)
      assert.equal(flashNormalized.ready, false)
      assert.equal(flashNormalized.download_state, 'verifying')
      assert.equal(flashNormalized.download_percent, 100)
      assert.equal(flashNormalized.vram_badge, flashExisting.vram_badge)
      assert.equal(flashNormalized.description, flashExisting.description)
      assert.equal(getModelStatusBadge({ ...flashNormalized, download_state: 'idle' }).label, '◐ Verified (Runtime Needed)')

      // kiyo-v4: fully ready
      const kiyoExisting = byId.get('kiyo-v4')
      const kiyoNormalized = normalizeHubItem(
        {
          model_id: 'kiyo-v4',
          category: 'restoration',
          installed: true,
          verified: true,
          ready: true,
          local_path: 'F:\\kukkiri\\models\\ltx-v1.2\\restorer.safetensors',
          download: { state: 'completed', bytes_done: 39, bytes_total: 39 },
          reason: null,
        },
        kiyoExisting,
      )
      assert.equal(kiyoNormalized.category, 'restoration')
      assert.equal(kiyoNormalized.ready, true)
      assert.equal(kiyoNormalized.download_percent, 100)
      assert.equal(kiyoNormalized.reason, null)
      assert.equal(kiyoNormalized.vram_badge, kiyoExisting.vram_badge)
      assert.equal(getModelStatusBadge(kiyoNormalized).label, '● Ready')

      // Truthful Downloaded & Not Installed badges
      assert.equal(
        getModelStatusBadge({ installed: true, verified: false, ready: false, download_state: 'idle' }).label,
        '◐ Downloaded',
      )
      assert.equal(
        getModelStatusBadge({ installed: false, verified: false, ready: false, download_state: 'idle' }).label,
        '○ Not Installed',
      )
    })
  })

  it('groups core + specialist models into categories and collapsible multi-variant families', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/ModelHubPanel.tsx')
      const {
        BUILTIN_MODEL_CATALOG,
        normalizeHubItem,
        groupModelsByCategoryAndFamily,
        computeHubDisclosureState,
      } = mod

      const specialistFixtures = [
        { model_id: 'yunet-face-router', display_name: 'YuNet Face Router', category: 'specialist', specialist: true, installed: true, verified: true, ready: true },
        { model_id: 'codeformer-face', display_name: 'CodeFormer Face', category: 'specialist', specialist: true, installed: true, verified: false, ready: false },
        { model_id: 'gfpgan-v1.4', display_name: 'GFPGAN v1.4', category: 'specialist', specialist: true, installed: false, verified: false, ready: false },
        { model_id: 'restormer-defocus', display_name: 'Restormer Defocus Deblurring', category: 'specialist', specialist: true },
        { model_id: 'restormer-motion', display_name: 'Restormer Motion Deblurring', category: 'specialist', specialist: true },
        { model_id: 'arcface-w600k-r50', display_name: 'ArcFace W600K R50', category: 'specialist', specialist: true, installed: true, verified: true, ready: true },
        { model_id: 'hyperswap-1a-256', display_name: 'HyperSwap 1A 256', category: 'specialist', specialist: true, installed: true, verified: false, ready: false },
        { model_id: 'xseg-3', display_name: 'XSeg 3', category: 'specialist', specialist: true },
        { model_id: 'edgeface-base', display_name: 'EdgeFace Base Scorer', category: 'specialist', specialist: true },
      ].map((item) => normalizeHubItem(item))

      const fullCatalog = [...BUILTIN_MODEL_CATALOG, ...specialistFixtures]
      const sections = groupModelsByCategoryAndFamily(fullCatalog)

      assert.deepEqual(
        sections.map((s: { id: string }) => s.id),
        ['restoration', 'upscale', 'detector', 'subtitle', 'lora'],
      )

      const restoration = sections.find((s: { id: string }) => s.id === 'restoration')
      assert.equal(restoration.totalCount, 12)
      const kiyo = restoration.families.find((f: { key: string }) => f.key === 'restoration:kiyo')
      const restormer = restoration.families.find((f: { key: string }) => f.key === 'restoration:restormer')
      const faceEnh = restoration.families.find((f: { key: string }) => f.key === 'restoration:face-enhancement')
      const faceId = restoration.families.find((f: { key: string }) => f.key === 'restoration:face-identity')
      const openJasna = restoration.families.find((f: { key: string }) => f.key === 'restoration:open-jasna')
      const seedvr2 = restoration.families.find((f: { key: string }) => f.key === 'restoration:seedvr2')

      assert.equal(kiyo.isMultiVariant, true)
      assert.deepEqual(kiyo.models.map((m: { model_id: string }) => m.model_id), ['kiyo-ltx-v1.2', 'kiyo-v4'])
      assert.equal(kiyo.vramSummary, '6–12 GB')
      assert.equal(restormer.isMultiVariant, true)
      assert.equal(restormer.models.length, 2)
      assert.equal(faceEnh.isMultiVariant, true)
      assert.equal(faceEnh.models.length, 2)
      assert.equal(faceEnh.installedCount, 1)
      assert.equal(faceEnh.readyCount, 0)
      assert.equal(faceId.isMultiVariant, true)
      assert.equal(faceId.models.length, 4)
      assert.deepEqual(
        faceId.models.map((m: { model_id: string }) => m.model_id),
        ['arcface-w600k-r50', 'hyperswap-1a-256', 'xseg-3', 'edgeface-base'],
      )
      assert.equal(faceId.installedCount, 2)
      assert.equal(faceId.readyCount, 1)
      assert.equal(openJasna.isMultiVariant, false)
      assert.equal(seedvr2.isMultiVariant, false)

      const upscale = sections.find((s: { id: string }) => s.id === 'upscale')
      const fastSpandrel = upscale.families.find((f: { key: string }) => f.key === 'upscale:fast-spandrel')
      const flashvsr = upscale.families.find((f: { key: string }) => f.key === 'upscale:flashvsr')
      assert.equal(fastSpandrel.isMultiVariant, true)
      assert.equal(fastSpandrel.models.length, 3)
      assert.equal(fastSpandrel.vramSummary, '6 GB Safe')
      assert.equal(flashvsr.isMultiVariant, false)

      const detector = sections.find((s: { id: string }) => s.id === 'detector')
      assert.equal(detector.totalCount, 2)
      assert.equal(detector.families[0].isMultiVariant, true)
      assert.deepEqual(
        detector.families[0].models.map((m: { model_id: string }) => m.model_id),
        ['rfdetr-seg-medium', 'yunet-face-router'],
      )

      // Future unknown models sharing a prefix auto-cluster into a multi-variant family
      const autoClustered = groupModelsByCategoryAndFamily([
        normalizeHubItem({ model_id: 'customsr-v1', category: 'upscale' }),
        normalizeHubItem({ model_id: 'customsr-v2', category: 'upscale' }),
        normalizeHubItem({ model_id: 'ghost-2-256', category: 'specialist' }),
        ...specialistFixtures.slice(5),
        normalizeHubItem({ model_id: 'solomodel', category: 'upscale' }),
      ])
      const autoUpscale = autoClustered.find((s: { id: string }) => s.id === 'upscale')
      const customFamily = autoUpscale.families.find((f: { key: string }) => f.key === 'upscale:auto:customsr')
      const soloEntry = autoUpscale.families.find((f: { key: string }) => f.key === 'upscale:single:solomodel')
      assert.equal(customFamily.isMultiVariant, true)
      assert.equal(customFamily.models.length, 2)
      assert.equal(soloEntry.isMultiVariant, false)
      const autoRest = autoClustered.find((s: { id: string }) => s.id === 'restoration')
      assert.equal(autoRest.families[0].models.length, 5)

      // Disclosure state: defaults, manual toggle, and search auto-expand
      const defaults = computeHubDisclosureState(sections, {}, {}, '')
      assert.equal(defaults.openCategories.restoration, true)
      assert.equal(defaults.openCategories.upscale, true)
      assert.equal(defaults.openFamilies['restoration:kiyo'], true)
      assert.equal(defaults.openFamilies['restoration:face-identity'], false)
      assert.equal(defaults.openFamilies['upscale:fast-spandrel'], false)

      const toggled = computeHubDisclosureState(
        sections,
        { upscale: false },
        { 'restoration:face-identity': true, 'restoration:kiyo': false },
        '',
      )
      assert.equal(toggled.openCategories.upscale, false)
      assert.equal(toggled.openFamilies['restoration:face-identity'], true)
      assert.equal(toggled.openFamilies['restoration:kiyo'], false)

      const searching = computeHubDisclosureState(
        sections,
        { restoration: false, upscale: false },
        { 'restoration:face-identity': false, 'upscale:fast-spandrel': false },
        'hyperswap',
      )
      assert.equal(searching.openCategories.restoration, true)
      assert.equal(searching.openCategories.upscale, true)
      assert.equal(searching.openFamilies['restoration:face-identity'], true)
      assert.equal(searching.openFamilies['upscale:fast-spandrel'], true)
    })
  })

  it('renders collapsible category accordions, nested variation lists, expand/collapse controls, and search auto-expand', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/ModelHubPanel.tsx')
      const { ModelHubPanel, BUILTIN_MODEL_CATALOG, normalizeHubItem } = mod

      const fullCatalog = [
        ...BUILTIN_MODEL_CATALOG,
        ...[
          { model_id: 'yunet-face-router', display_name: 'YuNet Face Router', category: 'specialist', specialist: true },
          { model_id: 'codeformer-face', display_name: 'CodeFormer Face', category: 'specialist', specialist: true },
          { model_id: 'gfpgan-v1.4', display_name: 'GFPGAN v1.4', category: 'specialist', specialist: true, description: 'TencentARC GFPGAN v1.4 face restoration checkpoint.' },
          { model_id: 'restormer-defocus', display_name: 'Restormer Defocus', category: 'specialist', specialist: true },
          { model_id: 'restormer-motion', display_name: 'Restormer Motion', category: 'specialist', specialist: true },
          { model_id: 'arcface-w600k-r50', display_name: 'ArcFace W600K R50', category: 'specialist', specialist: true },
          { model_id: 'hyperswap-1a-256', display_name: 'HyperSwap 1A 256', category: 'specialist', specialist: true },
          { model_id: 'xseg-3', display_name: 'XSeg 3', category: 'specialist', specialist: true },
          { model_id: 'edgeface-base', display_name: 'EdgeFace Base Scorer', category: 'specialist', specialist: true },
        ].map((item) => normalizeHubItem(item)),
      ]

      const html = renderToStaticMarkup(
        createElement(ModelHubPanel, {
          coreBaseUrl: null,
          sessionToken: null,
          coreConnected: false,
          initialModels: fullCatalog,
        }),
      )

      // Bulk expand/collapse controls present and enabled when not searching
      assert.match(html, /Expand All/)
      assert.match(html, /Collapse All/)
      assert.doesNotMatch(html, /disabled=""[^>]*>Expand All/)

      // All 5 category sections rendered and open by default
      for (const catId of ['restoration', 'upscale', 'detector', 'subtitle', 'lora']) {
        assert.ok(html.includes(`data-category-section="${catId}"`), `missing section ${catId}`)
        assert.match(
          html,
          new RegExp(`id="m3-hub-cat-header-${catId}"[^>]*aria-expanded="true"`),
        )
      }

      // Multi-variant families expose exact variation counts and default collapse state
      assert.match(html, /4 variations/)
      assert.match(html, /3 variations/)
      assert.match(html, /2 variations/)
      assert.match(
        html,
        /id="m3-hub-fam-header-restoration-face-identity"[^>]*aria-expanded="false"/,
      )
      assert.match(
        html,
        /id="m3-hub-fam-panel-restoration-face-identity"[^>]*hidden=""/,
      )
      assert.match(
        html,
        /id="m3-hub-fam-header-upscale-fast-spandrel"[^>]*aria-expanded="false"/,
      )
      assert.match(
        html,
        /id="m3-hub-fam-header-restoration-kiyo"[^>]*aria-expanded="true"/,
      )

      // Single-hit search auto-expands the category and displays the match directly without a redundant 1-item wrapper
      const searchSingleHtml = renderToStaticMarkup(
        createElement(ModelHubPanel, {
          coreBaseUrl: null,
          sessionToken: null,
          coreConnected: false,
          initialModels: fullCatalog,
          initialSearch: 'hyperswap',
        }),
      )
      assert.ok(searchSingleHtml.includes('data-model-id="hyperswap-1a-256"'))
      assert.ok(!searchSingleHtml.includes('data-model-id="fast.span"'))
      assert.match(
        searchSingleHtml,
        /id="m3-hub-cat-header-restoration"[^>]*aria-expanded="true"/,
      )
      assert.doesNotMatch(
        searchSingleHtml,
        /id="m3-hub-cat-panel-restoration"[^>]*hidden=""/,
      )
      assert.match(searchSingleHtml, /disabled=""[^>]*>Expand All/)

      // Multi-hit search auto-expands collapsed multi-variant families to reveal matching variations
      const searchFamilyHtml = renderToStaticMarkup(
        createElement(ModelHubPanel, {
          coreBaseUrl: null,
          sessionToken: null,
          coreConnected: false,
          initialModels: fullCatalog,
          initialSearch: 'face',
        }),
      )
      assert.ok(searchFamilyHtml.includes('data-model-id="arcface-w600k-r50"'))
      assert.ok(searchFamilyHtml.includes('data-model-id="edgeface-base"'))
      assert.ok(searchFamilyHtml.includes('data-model-id="codeformer-face"'))
      assert.match(
        searchFamilyHtml,
        /id="m3-hub-fam-header-restoration-face-identity"[^>]*aria-expanded="true"/,
      )
      assert.doesNotMatch(
        searchFamilyHtml,
        /id="m3-hub-fam-panel-restoration-face-identity"[^>]*hidden=""/,
      )
      assert.match(
        searchFamilyHtml,
        /id="m3-hub-fam-header-restoration-face-enhancement"[^>]*aria-expanded="true"/,
      )
      assert.doesNotMatch(
        searchFamilyHtml,
        /id="m3-hub-fam-panel-restoration-face-enhancement"[^>]*hidden=""/,
      )

      // Detectors tab includes YuNet face router alongside RF-DETR
      const detectorHtml = renderToStaticMarkup(
        createElement(ModelHubPanel, {
          coreBaseUrl: null,
          sessionToken: null,
          coreConnected: false,
          initialModels: fullCatalog,
          initialCategory: 'detector',
        }),
      )
      assert.match(detectorHtml, /Detectors \(2\)/)
      assert.ok(detectorHtml.includes('data-model-id="rfdetr-seg-medium"'))
      assert.ok(detectorHtml.includes('data-model-id="yunet-face-router"'))
      assert.ok(!detectorHtml.includes('data-model-id="kiyo-ltx-v1.2"'))
    })
  })

  it('keeps download failure reason separate from catalog reason (item 1)', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/ModelHubPanel.tsx')
      const { ModelHubPanel, normalizeHubItem, getDownloadFailureMessage } = mod

      const failed = normalizeHubItem({
        model_id: 'faster-whisper-small',
        category: 'subtitle',
        installed: false,
        verified: false,
        ready: false,
        download_supported: true,
        reason_code: 'model_missing',
        reason: 'model_missing',
        download_state: {
          state: 'failed',
          bytes_done: 0,
          bytes_total: null,
          percent: null,
          reason_code: 'io_error',
          reason: 'Disk full while writing checkpoint.',
        },
      })

      assert.equal(failed.reason, 'model_missing')
      assert.equal(failed.reason_code, 'model_missing')
      assert.equal(failed.download_reason_code, 'io_error')
      assert.equal(failed.download_reason, 'Disk full while writing checkpoint.')

      const message = getDownloadFailureMessage(failed)
      assert.ok(message.includes('Disk full while writing checkpoint.'))
      assert.ok(!message.includes('model_missing'))

      const html = renderToStaticMarkup(
        createElement(ModelHubPanel, {
          coreBaseUrl: null,
          sessionToken: null,
          coreConnected: false,
          initialModels: [failed],
        }),
      )
      assert.match(html, /role="alert"/)
      assert.ok(html.includes('Disk full while writing checkpoint.'))
      assert.ok(!html.includes('Download failed: model_missing'))
    })
  })

  it('reconciles POST 409 download_in_progress and network errors via GET (item 2)', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/ModelHubPanel.tsx')
      const {
        shouldReconcileDownloadError,
        reconcileDownloadState,
        normalizeHubItem,
      } = mod

      assert.equal(shouldReconcileDownloadError(409, 'download_in_progress'), true)
      assert.equal(shouldReconcileDownloadError(409, 'download_unsupported'), false)
      assert.equal(shouldReconcileDownloadError(null, null), true)
      assert.equal(shouldReconcileDownloadError(500, 'internal_error'), false)

      const existing = normalizeHubItem({
        model_id: 'kiyo-v4',
        category: 'restoration',
        download_state: 'idle',
        download_percent: 0,
      })

      const activeSnapshot = {
        model_id: 'kiyo-v4',
        download_state: {
          state: 'downloading',
          bytes_done: 100,
          bytes_total: 400,
          percent: 25,
          reason_code: null,
          reason: null,
        },
      }
      const reconciledActive = await reconcileDownloadState(
        async () => ({ ok: true, status: 200, json: async () => activeSnapshot }),
        'http://127.0.0.1:43127',
        'kiyo-v4',
        { Authorization: 'Bearer t' },
        existing,
      )
      assert.equal(reconciledActive?.download_state, 'downloading')
      assert.equal(reconciledActive?.download_percent, 25)
      assert.equal(reconciledActive?.download_bytes_total, 400)

      const reconciledMissing = await reconcileDownloadState(
        async () => ({ ok: false, status: 404, json: async () => ({}) }),
        'http://127.0.0.1:43127',
        'kiyo-v4',
        { Authorization: 'Bearer t' },
        existing,
      )
      assert.equal(reconciledMissing, null)
    })
  })

  it('disables download button with truthful label when download_supported is false (item 3)', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/ModelHubPanel.tsx')
      const {
        ModelHubPanel,
        getModelDownloadButtonPresentation,
        isModelDownloadButtonDisabled,
        normalizeHubItem,
      } = mod

      const lora = normalizeHubItem({
        model_id: 'lora-abc123',
        display_name: 'My Registered LoRA',
        category: 'lora',
        installed: true,
        verified: true,
        ready: true,
        download_supported: false,
      })

      assert.deepEqual(getModelDownloadButtonPresentation(lora, false), {
        label: 'Re-Verify Unavailable',
        primary: false,
      })
      assert.equal(isModelDownloadButtonDisabled(lora, false), true)

      const unpinned = normalizeHubItem({
        model_id: 'open-jasna-ltx',
        category: 'restoration',
        installed: false,
        verified: false,
        ready: false,
        download_supported: false,
      })
      assert.deepEqual(getModelDownloadButtonPresentation(unpinned, false), {
        label: 'Download Unavailable',
        primary: false,
      })
      assert.equal(isModelDownloadButtonDisabled(unpinned, false), true)

      const html = renderToStaticMarkup(
        createElement(ModelHubPanel, {
          coreBaseUrl: null,
          sessionToken: null,
          coreConnected: false,
          initialModels: [lora],
        }),
      )
      assert.match(html, /<button[^>]*disabled=""[^>]*>Re-Verify Unavailable<\/button>/)
      assert.doesNotMatch(html, /Re-Verify SHA-256/)
    })
  })

  it('labels installed unverified models as Verify Files and explains folder cleanup codes (item 4)', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/ModelHubPanel.tsx')
      const {
        getModelDownloadButtonPresentation,
        getDownloadFailureMessage,
        normalizeHubItem,
      } = mod

      assert.deepEqual(
        getModelDownloadButtonPresentation(
          {
            installed: true,
            verified: false,
            ready: false,
            download_supported: true,
            requires_hf_token: false,
            download_state: 'idle',
          },
          false,
        ),
        { label: 'Verify Files', primary: true },
      )

      const mismatchCodes = [
        'existing_artifact_mismatch',
        'unmanifested_artifact',
        'revision_marker_missing',
        'revision_marker_unreadable',
        'revision_mismatch',
        'artifact_hash_mismatch',
      ]
      for (const code of mismatchCodes) {
        const failed = normalizeHubItem({
          model_id: 'faster-whisper-small',
          installed: true,
          verified: false,
          ready: false,
          download_state: { state: 'failed', reason_code: code, reason: code },
        })
        const msg = getDownloadFailureMessage(failed)
        assert.match(msg, /move or remove that model's folder and download again/i, `expected folder cleanup advice for ${code}, got: ${msg}`)
      }
    })
  })

  it('resets percent to 0 on download start and renders indeterminate bar when bytes_total is null (item 5)', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/ModelHubPanel.tsx')
      const {
        ModelHubPanel,
        getStartingDownloadPatch,
        isDownloadProgressIndeterminate,
        normalizeHubItem,
      } = mod

      const prev = normalizeHubItem({
        model_id: 'kiyo-v4',
        installed: true,
        verified: true,
        ready: true,
        download_state: { state: 'completed', bytes_done: 1000, bytes_total: 1000, percent: 100 },
      })
      const patch = getStartingDownloadPatch(prev)
      assert.equal(patch.download_state, 'downloading')
      assert.equal(patch.download_percent, 0)
      assert.equal(patch.download_bytes_done, 0)
      assert.equal(patch.download_bytes_total, null)
      assert.equal(patch.download_reason_code, null)
      assert.equal(patch.download_reason, null)

      const unknownSize = normalizeHubItem({
        model_id: 'faster-whisper-small',
        category: 'subtitle',
        download_state: { state: 'downloading', bytes_done: 1024, bytes_total: null, percent: null },
      })
      assert.equal(isDownloadProgressIndeterminate(unknownSize), true)

      const html = renderToStaticMarkup(
        createElement(ModelHubPanel, {
          coreBaseUrl: null,
          sessionToken: null,
          coreConnected: false,
          initialModels: [unknownSize],
        }),
      )
      assert.match(html, /nle-progress-fill-indeterminate/)
      assert.doesNotMatch(html, /<span>0%<\/span>/)
      assert.doesNotMatch(html, /aria-valuenow="0"/)
    })
  })

  it('follows server non_commercial_accepted boolean both ways (item 6)', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/ModelHubPanel.tsx')
      const { resolveServerLicenseAcceptance } = mod

      assert.equal(resolveServerLicenseAcceptance({ non_commercial_accepted: true }, false), true)
      assert.equal(resolveServerLicenseAcceptance({ non_commercial_accepted: false }, true), false)
      assert.equal(resolveServerLicenseAcceptance({}, true), true)
      assert.equal(resolveServerLicenseAcceptance({ non_commercial_accepted: 'yes' }, false), false)
    })
  })

  it('reports real errors for HF token and custom LoRA when core fails (item 7)', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/ModelHubPanel.tsx')
      const { saveHfTokenRequest, registerCustomLoraRequest } = mod

      const hfFail = await saveHfTokenRequest(
        async () => ({
          ok: false,
          status: 401,
          json: async () => ({ error: { message: 'Invalid session token.' } }),
        }),
        'http://127.0.0.1:43127',
        { Authorization: 'Bearer bad' },
        'hf_test',
      )
      assert.equal(hfFail.ok, false)
      assert.match(hfFail.error, /Invalid session token/)

      const hfNetFail = await saveHfTokenRequest(
        async () => { throw new Error('ECONNREFUSED') },
        'http://127.0.0.1:43127',
        { Authorization: 'Bearer t' },
        'hf_test',
      )
      assert.equal(hfNetFail.ok, false)
      assert.match(hfNetFail.error, /ECONNREFUSED/)

      const loraFail = await registerCustomLoraRequest(
        async () => ({
          ok: false,
          status: 400,
          json: async () => ({ error: { message: 'The LoRA file does not exist.' } }),
        }),
        'http://127.0.0.1:43127',
        { Authorization: 'Bearer t' },
        'F:\\missing.safetensors',
      )
      assert.equal(loraFail.ok, false)
      assert.match(loraFail.error, /does not exist/)
    })
  })

  it('checks cancel response and guards against late poll responses (item 8)', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/ModelHubPanel.tsx')
      const { cancelDownloadRequest, shouldApplyPollResult } = mod

      const failCancel = await cancelDownloadRequest(
        async () => ({
          ok: false,
          status: 500,
          json: async () => ({ error: { message: 'Worker busy.' } }),
        }),
        'http://127.0.0.1:43127',
        'kiyo-v4',
        { Authorization: 'Bearer t' },
      )
      assert.equal(failCancel.ok, false)
      assert.match(failCancel.error, /Worker busy/)

      const okCancel = await cancelDownloadRequest(
        async () => ({
          ok: true,
          status: 200,
          json: async () => ({ model_id: 'kiyo-v4', download_state: { state: 'cancelled' } }),
        }),
        'http://127.0.0.1:43127',
        'kiyo-v4',
        { Authorization: 'Bearer t' },
      )
      assert.equal(okCancel.ok, true)
      assert.equal(okCancel.downloadState?.state, 'cancelled')

      assert.equal(shouldApplyPollResult(2, 1), false)
      assert.equal(shouldApplyPollResult(2, 2), true)
    })
  })

  it('stops polling on 404 or repeated errors (item 9)', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/ModelHubPanel.tsx')
      const { evaluatePollFailure } = mod

      assert.equal(evaluatePollFailure(404, 0).stop, true)
      assert.equal(evaluatePollFailure(500, 0).stop, false)
      assert.equal(evaluatePollFailure(500, 0).nextErrors, 1)
      assert.equal(evaluatePollFailure(500, 1).stop, false)
      assert.equal(evaluatePollFailure(500, 2).stop, true)
      assert.equal(evaluatePollFailure(null, 2).stop, true)
    })
  })

  it('shows Verifying only on clicked adopt button and disables all adopt/import buttons (item 10)', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/ModelHubPanel.tsx')
      const { getAdoptButtonPresentation, getImportButtonPresentation } = mod

      assert.deepEqual(getAdoptButtonPresentation('kiyo-ltx-v1.2', null), {
        label: 'Adopt Local Weights',
        disabled: false,
      })
      assert.deepEqual(getAdoptButtonPresentation('kiyo-ltx-v1.2', 'kiyo-ltx-v1.2'), {
        label: 'Verifying…',
        disabled: true,
      })
      assert.deepEqual(getAdoptButtonPresentation('kiyo-v4', 'kiyo-ltx-v1.2'), {
        label: 'Adopt Local Weights',
        disabled: true,
      })
      assert.deepEqual(getImportButtonPresentation('kiyo-ltx-v1.2'), {
        label: 'Import from Kukkiri',
        disabled: true,
      })
      assert.deepEqual(getImportButtonPresentation('__top__'), {
        label: 'Verifying…',
        disabled: true,
      })
      assert.deepEqual(getImportButtonPresentation(null), {
        label: 'Import from Kukkiri',
        disabled: false,
      })
    })
  })

  it('maps server reason codes to readable notes and handles unknown codes generically (item 11)', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/ModelHubPanel.tsx')
      const { formatReasonCodeNote, modelStatusNote } = mod

      assert.match(formatReasonCodeNote('hf_token_required'), /HF_TOKEN/i)
      assert.match(formatReasonCodeNote('dependency_missing'), /Spandrel/i)
      assert.match(formatReasonCodeNote('runtime_source_mismatch'), /PyAV/i)
      assert.match(formatReasonCodeNote('cuda_unavailable'), /CUDA/i)
      assert.match(formatReasonCodeNote('specialist_adapter_unavailable'), /specialist/i)
      assert.match(formatReasonCodeNote('weights_root_unconfigured'), /weights folder/i)
      assert.match(formatReasonCodeNote('brand_new_code_xyz'), /brand_new_code_xyz/)

      assert.match(
        modelStatusNote({ installed: true, ready: false, reason: 'dependency_missing' }),
        /Spandrel/i,
      )
      assert.match(
        modelStatusNote({ installed: true, ready: false, reason: 'some_unknown_reason' }),
        /some_unknown_reason/,
      )
    })
  })

  it('has no fake local_path on uninstalled fallback entries and matches pinned byte counts (item 12)', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/ModelHubPanel.tsx')
      const { BUILTIN_MODEL_CATALOG } = mod

      for (const entry of BUILTIN_MODEL_CATALOG) {
        if (!entry.installed) {
          assert.equal(entry.local_path, null, `${entry.model_id} must not set local_path when not installed`)
        }
      }

      const sizeOf = (id: string) =>
        BUILTIN_MODEL_CATALOG.find((m: { model_id: string }) => m.model_id === id)?.size_label
      assert.match(sizeOf('kiyo-ltx-v1.2'), /15\.4 GB/)
      assert.match(sizeOf('rfdetr-seg-medium'), /197 MB/)
      assert.match(sizeOf('faster-whisper-small'), /464 MB/)
      assert.match(sizeOf('seedvr2-3b'), /12\.6 GB/)
      assert.match(sizeOf('flashvsr-plus'), /5\.3 GB/)
      assert.match(sizeOf('kiyo-v4'), /431 MB/)
      assert.match(sizeOf('open-jasna-ltx'), /not pinned/i)
    })
  })
})

describe('StudioTimelinePreview (timecode dual-sync & Before/After view modes)', () => {
  it('formats and parses timecodes accurately across edge cases', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/StudioTimelinePreview.tsx')
      const { formatSecondsToTimecode, parseTimecodeToSeconds } = mod

      assert.equal(formatSecondsToTimecode(0), '00:00:00')
      assert.equal(formatSecondsToTimecode(40), '00:00:40')
      assert.equal(formatSecondsToTimecode(3661), '01:01:01')
      assert.equal(formatSecondsToTimecode(-12), '00:00:00')
      assert.equal(formatSecondsToTimecode(64.6), '00:01:05')

      assert.equal(parseTimecodeToSeconds('45'), 45)
      assert.equal(parseTimecodeToSeconds('02:30'), 150)
      assert.equal(parseTimecodeToSeconds('01:02:03'), 3723)
      assert.equal(parseTimecodeToSeconds('  00:00:05  '), 5)
      assert.equal(parseTimecodeToSeconds(''), null)
      assert.equal(parseTimecodeToSeconds('bad'), null)
      assert.equal(parseTimecodeToSeconds('1:-2'), null)
      assert.equal(parseTimecodeToSeconds('1:2:3:4'), null)
    })
  })

  it('renders all 4 Before / After view modes with Light & Dark theme support', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/StudioTimelinePreview.tsx')
      const { StudioTimelinePreview, PREVIEW_VIEW_MODES } = mod

      assert.deepEqual(
        PREVIEW_VIEW_MODES.map((m: { id: string }) => m.id),
        ['split', 'side-by-side', 'before', 'after'],
      )

      const splitHtml = renderToStaticMarkup(
        createElement(StudioTimelinePreview, { initialViewMode: 'split' }),
      )
      assert.match(splitHtml, /data-view-mode="split"/)
      assert.match(splitHtml, /Split Wipe/)
      assert.match(splitHtml, /Side-by-Side/)
      assert.match(splitHtml, /Original Only/)
      assert.match(splitHtml, /Restored Only/)
      assert.match(splitHtml, /data-nirmal-theme="paper"/)
      assert.match(splitHtml, /nle-split-divider/)

      const sbsHtml = renderToStaticMarkup(
        createElement(StudioTimelinePreview, { initialViewMode: 'side-by-side' }),
      )
      assert.match(sbsHtml, /data-view-mode="side-by-side"/)
      assert.match(sbsHtml, /m3-sbs-grid/)
      assert.ok(!sbsHtml.includes('nle-split-divider'))

      const beforeHtml = renderToStaticMarkup(
        createElement(StudioTimelinePreview, { initialViewMode: 'before' }),
      )
      assert.match(beforeHtml, /data-view-mode="before"/)
      assert.ok(beforeHtml.includes('nle-scene-source'))
      assert.ok(!beforeHtml.includes('nle-scene-restored'))

      const afterHtml = renderToStaticMarkup(
        createElement(StudioTimelinePreview, { initialViewMode: 'after' }),
      )
      assert.match(afterHtml, /data-view-mode="after"/)
      assert.ok(afterHtml.includes('nle-scene-restored'))
      assert.ok(!afterHtml.includes('nle-scene-source'))
    })
  })
})

describe('QuickProcessingDeck (stage combinations & Quick Quality profiles)', () => {
  it('maps every stage toggle combination to the exact API v2 mode', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/QuickProcessingDeck.tsx')
      const { resolveWorkflowModeFromStages, resolveQuickWorkflow } = mod

      assert.equal(
        resolveWorkflowModeFromStages({ demosaic: false, rescue: false, upscale: false, subtitles: false }),
        null,
      )
      assert.equal(
        resolveWorkflowModeFromStages({ demosaic: true, rescue: false, upscale: false, subtitles: false }),
        'restore_only',
      )
      assert.equal(
        resolveWorkflowModeFromStages({ demosaic: false, rescue: true, upscale: false, subtitles: false }),
        'restore_only',
      )
      assert.equal(
        resolveWorkflowModeFromStages({ demosaic: false, rescue: false, upscale: true, subtitles: false }),
        'upscale_only',
      )
      assert.equal(
        resolveWorkflowModeFromStages({ demosaic: true, rescue: false, upscale: true, subtitles: false }),
        'restore_then_upscale',
      )
      assert.equal(
        resolveWorkflowModeFromStages({ demosaic: false, rescue: false, upscale: false, subtitles: true }),
        'subtitle_only',
      )
      assert.equal(
        resolveWorkflowModeFromStages({ demosaic: true, rescue: false, upscale: false, subtitles: true }),
        'restore_only_and_subtitle',
      )
      assert.equal(
        resolveWorkflowModeFromStages({ demosaic: false, rescue: false, upscale: true, subtitles: true }),
        'upscale_only_and_subtitle',
      )
      assert.equal(
        resolveWorkflowModeFromStages({ demosaic: true, rescue: true, upscale: true, subtitles: true }),
        'restore_then_upscale_and_subtitle',
      )

      const rescueOnly = resolveQuickWorkflow(
        { demosaic: false, rescue: true, upscale: false, subtitles: false },
        'max_two_stage',
      )
      assert.equal(rescueOnly.mode, 'restore_only')
      assert.equal(rescueOnly.modeLabel, 'Prior-Demosaic Rescue Only')
      assert.equal(rescueOnly.selectedModels[0]!.model, 'LTX-2.5 → SeedVR2-3B')
    })
  })

  it('renders stage chips, all 3 Quick Quality profiles, and disables launch when empty', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/QuickProcessingDeck.tsx')
      const { QuickProcessingDeck, QUICK_QUALITY_PROFILES } = mod

      assert.deepEqual(
        QUICK_QUALITY_PROFILES.map((p: { label: string }) => p.label),
        ['Fast 3060 Safe', 'Balanced 4070 FP8', 'Max 2-Stage'],
      )

      const activeHtml = renderToStaticMarkup(
        createElement(QuickProcessingDeck, {
          initialStages: { demosaic: true, rescue: true, upscale: true, subtitles: true },
          initialQuality: 'fast_3060_safe',
        }),
      )
      assert.match(activeHtml, /De-Mosaic \/ LTX/)
      assert.match(activeHtml, /Prior-Demosaic Rescue/)
      assert.match(activeHtml, /4× AI Upscale/)
      assert.match(activeHtml, /Auto English Subtitles/)
      assert.match(activeHtml, /Fast 3060 Safe/)
      assert.match(activeHtml, /Balanced 4070 FP8/)
      assert.match(activeHtml, /Max 2-Stage/)
      assert.match(activeHtml, /v2 Mode: restore_then_upscale_and_subtitle/)
      assert.match(activeHtml, /6 GB Safe · INT8/)
      assert.match(activeHtml, /<button[^>]*class="m3-deck-launch"[^>]*>Launch Workflow<\/button>/)

      const emptyHtml = renderToStaticMarkup(
        createElement(QuickProcessingDeck, {
          initialStages: { demosaic: false, rescue: false, upscale: false, subtitles: false },
        }),
      )
      assert.match(emptyHtml, /v2 Mode: none/)
      assert.match(emptyHtml, /Select at least one stage to configure a workflow/)
      assert.match(emptyHtml, /<button[^>]*class="m3-deck-launch"[^>]*disabled=""[^>]*>Launch Workflow<\/button>/)
    })
  })

  it('resolves exact restoration and upscaler model IDs via resolveQuickProfileModels', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/QuickProcessingDeck.tsx')
      const { QuickProcessingDeck, resolveQuickProfileModels } = mod

      const fast = resolveQuickProfileModels('fast_3060_safe')
      assert.equal(fast.restorationModelId, 'kiyo-v4')
      assert.equal(fast.upscalerModelId, 'fast.span')
      assert.match(fast.restorationLabel, /BasicVSR\+\+ Fast · ~150 MB VRAM/)
      assert.equal(fast.upscalerLabel, 'fast.span 4x')
      assert.equal(fast.guidedReAnchor, false)

      const balanced = resolveQuickProfileModels('balanced_4070_fp8')
      assert.equal(balanced.restorationModelId, 'kiyo-ltx-v1.2')
      assert.equal(balanced.upscalerModelId, 'fast.realplksr')
      assert.match(balanced.restorationLabel, /LTX-2\.5 22B/)
      assert.equal(balanced.upscalerLabel, 'fast.realplksr 4x')
      assert.equal(balanced.guidedReAnchor, true)

      const max = resolveQuickProfileModels('max_two_stage')
      assert.equal(max.restorationModelId, 'kiyo-ltx-v1.2')
      assert.equal(max.upscalerModelId, 'fast.realesrgan-x4plus')
      assert.match(max.restorationLabel, /Guided Re-Anchor/)
      assert.equal(max.upscalerLabel, 'fast.realesrgan-x4plus 4x')
      assert.equal(max.guidedReAnchor, true)

      const fastHtml = renderToStaticMarkup(
        createElement(QuickProcessingDeck, {
          initialStages: { demosaic: true, rescue: false, upscale: true, subtitles: false },
          initialQuality: 'fast_3060_safe',
        }),
      )
      assert.ok(fastHtml.includes('kiyo-v4 (BasicVSR++ Fast · ~150 MB VRAM)'))
      assert.ok(fastHtml.includes('fast.span 4x'))

      const balancedHtml = renderToStaticMarkup(
        createElement(QuickProcessingDeck, {
          initialStages: { demosaic: true, rescue: false, upscale: true, subtitles: false },
          initialQuality: 'balanced_4070_fp8',
        }),
      )
      assert.ok(balancedHtml.includes('kiyo-ltx-v1.2 (LTX-2.5 22B)'))
      assert.ok(balancedHtml.includes('fast.realplksr 4x'))

      const maxHtml = renderToStaticMarkup(
        createElement(QuickProcessingDeck, {
          initialStages: { demosaic: true, rescue: false, upscale: true, subtitles: false },
          initialQuality: 'max_two_stage',
        }),
      )
      assert.ok(maxHtml.includes('kiyo-ltx-v1.2 + Guided Re-Anchor'))
      assert.ok(maxHtml.includes('fast.realesrgan-x4plus 4x'))
    })
  })
})
