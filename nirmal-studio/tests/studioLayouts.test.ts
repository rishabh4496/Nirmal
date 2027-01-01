import assert from 'node:assert/strict'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, it } from 'node:test'
import { createServer } from 'vite'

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

describe('10 Studio Layouts, Settings Style tab, and All-Engine Instant Render', () => {
  it('registers all 10 layouts with spatial-glass (02) as the default and persists cleanly', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/lib/studioLayouts.ts')
      const {
        DEFAULT_STUDIO_LAYOUT,
        STUDIO_LAYOUTS,
        STUDIO_LAYOUT_IDS,
        STUDIO_LAYOUT_STORAGE_KEY,
        applyStudioLayoutToRoot,
        loadStudioLayout,
        saveStudioLayout,
      } = mod

      assert.equal(STUDIO_LAYOUTS.length, 10)
      assert.equal(STUDIO_LAYOUT_IDS.length, 10)
      assert.equal(DEFAULT_STUDIO_LAYOUT, 'spatial-glass')
      assert.equal(STUDIO_LAYOUTS[1]?.id, 'spatial-glass')

      const map = new Map<string, string>()
      const storage = {
        getItem: (k: string) => map.get(k) ?? null,
        setItem: (k: string, v: string) => { map.set(k, v) },
      }
      assert.equal(loadStudioLayout(storage), 'spatial-glass')
      assert.equal(saveStudioLayout('kinetic-3d', storage), true)
      assert.equal(map.get(STUDIO_LAYOUT_STORAGE_KEY), 'kinetic-3d')
      assert.equal(loadStudioLayout(storage), 'kinetic-3d')

      map.set(STUDIO_LAYOUT_STORAGE_KEY, 'not-a-layout')
      assert.equal(loadStudioLayout(storage), 'spatial-glass')

      const attrs: Record<string, string> = {}
      applyStudioLayoutToRoot('daylight-atelier', {
        setAttribute: (k: string, v: string) => { attrs[k] = v },
      })
      assert.equal(attrs['data-nirmal-layout'], 'daylight-atelier')
      assert.equal(attrs['data-nirmal-layout-scheme'], 'light')
    })
  })

  it('renders a dedicated Style tab with all 10 layout choices inside Settings', async () => {
    await withStudioServer(async (server) => {
      const prefsMod = await server.ssrLoadModule('/src/components/StudioPreferencesPanel.tsx')
      const { StudioPreferencesPanel } = prefsMod

      const dialogHtml = renderToStaticMarkup(createElement(StudioPreferencesPanel, { defaultOpen: true }))
      assert.match(dialogHtml, /role="tab"[^>]*>Style</)
      assert.match(dialogHtml, /Spatial Glass 2027/)
      assert.match(dialogHtml, /Obsidian NLE Cinema/)
      assert.match(dialogHtml, /Dual-View Grading Bay/)
      assert.match(dialogHtml, /Swiss Precision Hardware/)
      assert.match(dialogHtml, /Daylight Ceramic Atelier/)
      assert.match(dialogHtml, /Wide Cinema \+ Lower Deck/)
      assert.match(dialogHtml, /Kinetic 3D Stage-Flow/)
      assert.match(dialogHtml, /OLED Focus Canvas/)
      assert.match(dialogHtml, /Batch Filmstrip Studio/)
      assert.match(dialogHtml, /Optics Colorist HUD/)

      const embeddedHtml = renderToStaticMarkup(createElement(StudioPreferencesPanel, { variant: 'embedded' }))
      assert.match(embeddedHtml, /role="tab"[^>]*>Style</)
      assert.match(embeddedHtml, /data-layout-option="spatial-glass"/)
      assert.match(embeddedHtml, /data-layout-option="optics-hud"/)
    })
  })

  it('builds instant-render payloads for demosaic, deblur, face, upscale, subtitles, and multi-stage chains', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/lib/previewClient.ts')
      const { buildPreviewFrameBody, parseFrameResponse } = mod

      const base = {
        path: 'F:\\clip.mp4',
        frameIndex: 12,
        render: true,
        demosaic: { enabled: false, modelId: 'kiyo-v4', rescueMode: 'auto_guided', sensitivity: 'normal', quantization: 'auto' },
        upscale: { enabled: false, modelId: 'fast.span', family: 'fast', preset: 'balanced', scaleFactor: 4 },
      }

      const deblurBody = buildPreviewFrameBody({ ...base, blurRescue: { enabled: true, backend: 'restormer_defocus' } })
      assert.equal(deblurBody.render_mode, 'deblur')
      assert.equal(deblurBody.blur_rescue_enabled, true)
      assert.equal(deblurBody.blur_backend, 'restormer_defocus')

      const faceBody = buildPreviewFrameBody({ ...base, faceEnhancement: { enabled: true, backend: 'codeformer' } })
      assert.equal(faceBody.render_mode, 'face')
      assert.equal(faceBody.face_enhancement_enabled, true)
      assert.equal(faceBody.face_backend, 'codeformer')

      const subBody = buildPreviewFrameBody({ ...base, subtitlePreview: { enabled: true, checkpoint: 'faster-whisper-small', task: 'translate' } })
      assert.equal(subBody.render_mode, 'subtitle')
      assert.equal(subBody.subtitle_preview_enabled, true)
      assert.equal(subBody.subtitle_task, 'translate')

      const multiBody = buildPreviewFrameBody({
        ...base,
        demosaic: { ...base.demosaic, enabled: true },
        upscale: { ...base.upscale, enabled: true },
        blurRescue: { enabled: true },
        faceEnhancement: { enabled: true },
      })
      assert.equal(multiBody.render_mode, 'multi')
      assert.equal(multiBody.demosaic_enabled, true)
      assert.equal(multiBody.blur_rescue_enabled, true)
      assert.equal(multiBody.face_enhancement_enabled, true)
      assert.equal(multiBody.scale_factor, 4)

      const parsed = parseFrameResponse({
        frame_index: 12,
        original_data_url: 'data:image/png;base64,AAAA',
        rendered_data_url: 'data:image/png;base64,BBBB',
        render_ms: 140,
        model_used: 'kiyo-v4+restormer_defocus',
        stages_applied: ['kiyo-v4', 'restormer_defocus'],
        sharpness_delta_pct: 64.5,
        subtitle_text: 'Hello world',
        subtitle_language: 'en',
      })
      assert.equal(parsed.ok, true)
      if (parsed.ok) {
        assert.deepEqual(parsed.value.stagesApplied, ['kiyo-v4', 'restormer_defocus'])
        assert.equal(parsed.value.sharpnessDeltaPct, 64.5)
        assert.equal(parsed.value.subtitleText, 'Hello world')
        assert.equal(parsed.value.subtitleLanguage, 'en')
      }
    })
  })
})
