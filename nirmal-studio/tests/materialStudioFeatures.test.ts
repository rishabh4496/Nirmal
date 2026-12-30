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
      const { ModelHubPanel, BUILTIN_MODEL_CATALOG, MODEL_HUB_CATEGORIES } = mod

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
