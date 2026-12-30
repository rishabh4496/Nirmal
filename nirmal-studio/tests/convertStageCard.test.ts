import assert from 'node:assert/strict'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, it } from 'node:test'
import { createServer } from 'vite'
import type {
  ConvertEstimateReadout,
  ConvertStageCardProps,
  ConvertStageSettings,
} from '../src/components/ConvertStageCard.tsx'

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

async function loadCardModule(server: Awaited<ReturnType<typeof createServer>>) {
  return server.ssrLoadModule('/src/components/ConvertStageCard.tsx')
}

function makeSettings(overrides: Partial<ConvertStageSettings> = {}): ConvertStageSettings {
  return {
    preset: 'cinema_projector',
    codec: 'av1',
    bit_depth: 10,
    rate_mode: 'target_vmaf',
    target_vmaf: 95,
    target_size_mb: null,
    target_size_percent: null,
    crf: null,
    min_vmaf_floor: 93,
    encoder_preference: 'auto',
    audio_mode: 'aac_192k',
    deband: true,
    denoise: 'off',
    film_grain: 4,
    sharpen: 0,
    faststart: true,
    ...overrides,
  }
}

function makeEstimate(overrides: Partial<ConvertEstimateReadout> = {}): ConvertEstimateReadout {
  return {
    estimated_bytes: 196 * 1024 * 1024,
    estimated_ratio: 5.1,
    estimated_vmaf: 95.4,
    estimated_xpsnr: 42.1,
    chosen_crf: 26,
    encoder: 'libsvtav1',
    vmaf_floor_warning: null,
    ...overrides,
  }
}

function baseProps(overrides: Partial<ConvertStageCardProps> = {}): ConvertStageCardProps {
  const noop = () => undefined
  return {
    enabled: true,
    onToggle: noop,
    settings: makeSettings(),
    onChange: noop,
    sourceSizeBytes: 1024 * 1024 * 1024,
    estimate: null,
    availableEncoders: ['libsvtav1', 'av1_nvenc', 'libx265', 'hevc_nvenc', 'libx264'],
    postProcessContext: null,
    disabled: false,
    ...overrides,
  }
}

function extractIds(markup: string): string[] {
  return [...markup.matchAll(/\bid="([^"]+)"/g)].map((match) => match[1]!)
}

function extractLabelTargets(markup: string): string[] {
  return [...markup.matchAll(/\bfor="([^"]+)"/g)].map((match) => match[1]!)
}

describe('ConvertStageCard contract helpers', () => {
  it('applies all 4 quick presets with valid ConvertSettings invariants', async () => {
    await withStudioServer(async (server) => {
      const mod = await loadCardModule(server)
      const presetIds = ['cinema_projector', 'max_compress_5x', 'universal_tv_mobile', 'rtx_turbo_gpu'] as const

      for (const presetId of presetIds) {
        const next: ConvertStageSettings = mod.applyConvertPreset(presetId, mod.DEFAULT_CONVERT_SETTINGS)
        assert.equal(next.preset, presetId)
        assert.equal(Object.keys(next).sort().join(','), [
          'audio_mode',
          'bit_depth',
          'codec',
          'crf',
          'deband',
          'denoise',
          'encoder_preference',
          'faststart',
          'film_grain',
          'min_vmaf_floor',
          'preset',
          'rate_mode',
          'sharpen',
          'target_size_mb',
          'target_size_percent',
          'target_vmaf',
        ].join(','))
        if (next.codec === 'h264') assert.equal(next.bit_depth, 8)
        if (next.codec !== 'av1') assert.equal(next.film_grain, 0)
        if (next.rate_mode === 'target_size') {
          assert.ok(next.target_size_mb !== null || next.target_size_percent !== null)
        }
        if (next.rate_mode === 'crf') assert.notEqual(next.crf, null)
      }

      assert.equal(mod.applyConvertPreset('max_compress_5x').target_size_percent, 20)
      assert.equal(mod.applyConvertPreset('universal_tv_mobile').codec, 'hevc')
      assert.equal(mod.applyConvertPreset('rtx_turbo_gpu').encoder_preference, 'nvenc')
    })
  })

  it('enforces codec and rate-mode invariants in updateConvertSettings', async () => {
    await withStudioServer(async (server) => {
      const mod = await loadCardModule(server)
      const av1Base = makeSettings({ codec: 'av1', bit_depth: 10, film_grain: 12 })

      const toH264: ConvertStageSettings = mod.updateConvertSettings(av1Base, { codec: 'h264' })
      assert.equal(toH264.preset, 'custom')
      assert.equal(toH264.codec, 'h264')
      assert.equal(toH264.bit_depth, 8)
      assert.equal(toH264.film_grain, 0)

      const toHevc: ConvertStageSettings = mod.updateConvertSettings(av1Base, { codec: 'hevc' })
      assert.equal(toHevc.preset, 'custom')
      assert.equal(toHevc.bit_depth, 10)
      assert.equal(toHevc.film_grain, 0)

      const toSize: ConvertStageSettings = mod.updateConvertSettings(av1Base, { rate_mode: 'target_size' })
      assert.equal(toSize.target_size_percent, 20)
      assert.equal(toSize.target_size_mb, null)

      const toCrf: ConvertStageSettings = mod.updateConvertSettings(av1Base, { rate_mode: 'crf' })
      assert.equal(toCrf.crf, 28)
      assert.equal(Number.isInteger(toCrf.crf), true)

      const grainBlockedOnHevc: ConvertStageSettings = mod.updateConvertSettings(toHevc, { film_grain: 15 })
      assert.equal(grainBlockedOnHevc.film_grain, 0)

      const tenBitBlockedOnH264: ConvertStageSettings = mod.updateConvertSettings(toH264, { bit_depth: 10 })
      assert.equal(tenBitBlockedOnH264.bit_depth, 8)
    })
  })

  it('formats sizes, ratios, and header summaries cleanly', async () => {
    await withStudioServer(async (server) => {
      const mod = await loadCardModule(server)
      assert.equal(mod.formatBytes(1024 * 1024 * 1024), '1.00 GB')
      assert.equal(mod.formatBytes(196 * 1024 * 1024), '196 MB')
      assert.equal(mod.formatBytes(0), '0 B')
      assert.equal(mod.summarizeConvertStage(makeSettings()), 'AV1 10-bit · VMAF 95')
      assert.equal(
        mod.summarizeConvertStage(makeSettings({ codec: 'hevc', bit_depth: 10, film_grain: 0, rate_mode: 'target_vmaf' })),
        'HEVC hvc1 · 10-bit',
      )
      assert.equal(
        mod.summarizeConvertStage(makeSettings({ codec: 'h264', bit_depth: 8, film_grain: 0, rate_mode: 'crf', crf: 24 })),
        'H.264 8-bit · CRF 24',
      )
      assert.equal(
        mod.summarizeConvertStage(makeSettings({ rate_mode: 'target_size', target_size_percent: 20, target_size_mb: null })),
        'AV1 10-bit · 20% size',
      )
    })
  })
})

describe('ConvertStageCard SSR and accessibility', () => {
  it('renders compact collapsed header with switch off when disabled', async () => {
    await withStudioServer(async (server) => {
      const mod = await loadCardModule(server)
      const html = renderToStaticMarkup(createElement(mod.ConvertStageCard, baseProps({ enabled: false })))

      assert.match(html, /Convert &amp; Compress/)
      assert.match(html, /role="switch"/)
      assert.match(html, /aria-checked="false"/)
      assert.match(html, />Off</)
      assert.doesNotMatch(html, /Cinema Projector/)
      assert.doesNotMatch(html, /<details/)
      assert.match(html, /aria-hidden="true"/)
      assert.match(html, /stroke-width="1\.75"/)
    })
  })

  it('renders all 4 presets, rate mode selector, VMAF control, and postProcessContext when enabled', async () => {
    await withStudioServer(async (server) => {
      const mod = await loadCardModule(server)
      const html = renderToStaticMarkup(createElement(
        mod.ConvertStageCard,
        baseProps({
          postProcessContext: 'Compresses output after Demosaic / Upscale',
        }),
      ))

      assert.match(html, /aria-checked="true"/)
      assert.match(html, /AV1 10-bit · VMAF 95/)
      assert.match(html, /Compresses output after Demosaic \/ Upscale/)
      assert.match(html, /Cinema Projector/)
      assert.match(html, /Max Compress 5×/)
      assert.match(html, /Universal TV &amp; Mobile/)
      assert.match(html, /RTX Turbo GPU/)
      assert.match(html, /VMAF Target/)
      assert.match(html, /Target Size/)
      assert.match(html, /Manual CRF/)
      assert.match(html, /min="85"/)
      assert.match(html, /max="98"/)
      assert.match(html, /value="95"/)
      assert.match(html, /aria-pressed="true"/)
      // Zero emoji slop or backdrop-filter bloat
      assert.doesNotMatch(html, /[✦⚡●○▶❚🌙☀]/u)
      assert.doesNotMatch(html, /backdrop-filter/i)
    })
  })

  it('renders Target Size (% and explicit MB modes) with calculated estimate and Min VMAF floor', async () => {
    await withStudioServer(async (server) => {
      const mod = await loadCardModule(server)
      const percentHtml = renderToStaticMarkup(createElement(
        mod.ConvertStageCard,
        baseProps({
          sourceSizeBytes: 1000 * 1024 * 1024,
          settings: makeSettings({
            preset: 'max_compress_5x',
            rate_mode: 'target_size',
            target_size_percent: 20,
            target_size_mb: null,
            min_vmaf_floor: 93,
          }),
        }),
      ))
      assert.match(percentHtml, /% of original/)
      assert.match(percentHtml, /Target MB/)
      assert.match(percentHtml, /5\.0× smaller/)
      assert.match(percentHtml, /200 MB/)
      assert.match(percentHtml, /Min VMAF floor/)

      const mbHtml = renderToStaticMarkup(createElement(
        mod.ConvertStageCard,
        baseProps({
          sourceSizeBytes: 1000 * 1024 * 1024,
          settings: makeSettings({
            preset: 'custom',
            rate_mode: 'target_size',
            target_size_percent: null,
            target_size_mb: 250,
            min_vmaf_floor: 92,
          }),
        }),
      ))
      assert.match(mbHtml, /value="250"/)
      assert.match(mbHtml, /25%/)
      assert.match(mbHtml, /4\.0× smaller/)
    })
  })

  it('renders Manual CRF slider bounded 12 to 45', async () => {
    await withStudioServer(async (server) => {
      const mod = await loadCardModule(server)
      const html = renderToStaticMarkup(createElement(
        mod.ConvertStageCard,
        baseProps({
          settings: makeSettings({
            preset: 'custom',
            rate_mode: 'crf',
            crf: 28,
          }),
        }),
      ))
      assert.match(html, /min="12"/)
      assert.match(html, /max="45"/)
      assert.match(html, /value="28"/)
    })
  })

  it('renders live estimate strip honestly only when estimate is provided, with amber warning pill', async () => {
    await withStudioServer(async (server) => {
      const mod = await loadCardModule(server)
      const withoutEstimate = renderToStaticMarkup(createElement(mod.ConvertStageCard, baseProps({ estimate: null })))
      assert.doesNotMatch(withoutEstimate, /libsvtav1/)
      assert.doesNotMatch(withoutEstimate, /5\.1× smaller/)

      const withEstimate = renderToStaticMarkup(createElement(
        mod.ConvertStageCard,
        baseProps({
          sourceSizeBytes: 1024 * 1024 * 1024,
          estimate: makeEstimate({ vmaf_floor_warning: 'Predicted VMAF 91.2 is below floor 93.0' }),
        }),
      ))
      assert.match(withEstimate, /1\.00 GB/)
      assert.match(withEstimate, /196 MB/)
      assert.match(withEstimate, /5\.1× smaller/)
      assert.match(withEstimate, /VMAF 95\.4/)
      assert.match(withEstimate, /libsvtav1/)
      assert.match(withEstimate, /Predicted VMAF 91\.2 is below floor 93\.0/)
      assert.match(withEstimate, /--nrm-warning/)
      assert.match(withEstimate, /role="status"/)
    })
  })

  it('keeps Advanced Tuning collapsed by default and enforces codec lockouts and NVENC honesty', async () => {
    await withStudioServer(async (server) => {
      const mod = await loadCardModule(server)
      const av1Html = renderToStaticMarkup(createElement(mod.ConvertStageCard, baseProps()))

      // Collapsed by default
      assert.match(av1Html, /<details[^>]*>/)
      assert.doesNotMatch(av1Html, /<details[^>]*\bopen(?:=|[\s>])/)
      assert.match(av1Html, /Advanced tuning/)
      assert.match(av1Html, /HEVC \(hvc1\)/)
      assert.match(av1Html, /H\.264 Legacy/)
      assert.match(av1Html, /AAC 192k/)
      assert.match(av1Html, /Opus 128k/)
      assert.match(av1Html, /Copy original/)
      assert.match(av1Html, /10-bit Deband/)
      assert.match(av1Html, /Light 3D/)
      assert.match(av1Html, /NLMeans/)
      assert.match(av1Html, /Film grain synthesis/)
      assert.match(av1Html, /Contrast sharpen/)
      assert.match(av1Html, /Streaming faststart/)

      // h264 locks bit depth to 8-bit and disables film grain
      const h264Html = renderToStaticMarkup(createElement(
        mod.ConvertStageCard,
        baseProps({
          availableEncoders: ['libx264', 'libsvtav1'],
          settings: makeSettings({
            preset: 'custom',
            codec: 'h264',
            bit_depth: 8,
            film_grain: 0,
          }),
        }),
      ))
      assert.match(h264Html, /Bit depth<\/span><select[^>]*disabled=""/)
      assert.match(h264Html, /Film grain synthesis[\s\S]*?<input[^>]*type="range"[^>]*disabled=""/)
      assert.match(h264Html, /RTX NVENC \(unavailable\)/)
      assert.match(h264Html, /NVENC unavailable/)
    })
  })

  it('produces zero duplicate IDs and valid htmlFor targets when mounted twice', async () => {
    await withStudioServer(async (server) => {
      const mod = await loadCardModule(server)
      const html = renderToStaticMarkup(
        createElement(
          'div',
          null,
          createElement(mod.ConvertStageCard, baseProps({ estimate: makeEstimate() })),
          createElement(mod.ConvertStageCard, baseProps({
            settings: makeSettings({ preset: 'max_compress_5x', rate_mode: 'target_size', target_size_percent: 20 }),
            estimate: makeEstimate({ vmaf_floor_warning: 'Near floor' }),
          })),
        ),
      )

      const ids = extractIds(html)
      assert.ok(ids.length >= 20, `expected at least 20 unique IDs across two cards, got ${ids.length}`)
      assert.equal(new Set(ids).size, ids.length, `duplicate IDs found: ${ids.filter((id, i) => ids.indexOf(id) !== i).join(', ')}`)

      const idSet = new Set(ids)
      const targets = extractLabelTargets(html)
      assert.ok(targets.length >= 16, `expected label htmlFor targets, got ${targets.length}`)
      for (const target of targets) {
        assert.ok(idSet.has(target), `label htmlFor="${target}" has no matching id`)
      }
    })
  })

  it('disables interactive controls when disabled prop is true', async () => {
    await withStudioServer(async (server) => {
      const mod = await loadCardModule(server)
      const html = renderToStaticMarkup(createElement(mod.ConvertStageCard, baseProps({ disabled: true })))
      assert.match(html, /role="switch"[^>]*disabled=""/)
      assert.match(html, /aria-label="Rate control mode"[\s\S]*?<button[^>]*disabled=""/)
    })
  })
})
