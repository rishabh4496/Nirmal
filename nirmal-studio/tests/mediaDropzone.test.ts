import assert from 'node:assert/strict'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, it } from 'node:test'
import { createServer } from 'vite'
import {
  createDefaultUpscaleSettings,
  type DraftSourceItem,
  type UpscaleMode,
} from '../src/components/upscale/types.ts'
import { DEFAULT_RESTORATION_SETTINGS_V2 } from '../src/lib/upscaleApiV2.ts'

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

describe('MediaDropzone path helpers and SSR UI', () => {
  it('derives clean Windows default output paths and folders', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/MediaDropzone.tsx')
      assert.equal(mod.extractBaseName('F:\\Videos\\demo_clip.mp4'), 'demo_clip.mp4')
      assert.equal(mod.extractParentDirectory('F:\\Videos\\demo_clip.mp4'), 'F:\\Videos')
      assert.equal(mod.extractVideoExtension('F:\\Videos\\demo_clip.ts'), 'TS')
      assert.equal(mod.isLikelyVideoPath('F:\\Videos\\demo_clip.mkv'), true)
      assert.equal(mod.isLikelyVideoPath('F:\\Videos\\notes.txt'), false)
      assert.equal(mod.isLikelyVideoPath('F:\\Images\\sample.png'), false)
      assert.equal(mod.isLikelyImagePath('F:\\Images\\sample.png'), true)
      assert.equal(mod.isLikelyImagePath('F:\\Images\\photo.jpg'), true)
      assert.equal(mod.isLikelyImagePath('F:\\Images\\photo.JPEG'), true)
      assert.equal(mod.isLikelyImagePath('F:\\Images\\pic.webp'), true)
      assert.equal(mod.isLikelyImagePath('F:\\Videos\\demo_clip.mkv'), false)
      assert.equal(mod.isLikelyMediaPath('F:\\Images\\sample.png'), true)
      assert.equal(mod.isLikelyMediaPath('F:\\Images\\photo.jpg'), true)
      assert.equal(mod.isLikelyMediaPath('F:\\Images\\pic.webp'), true)
      assert.equal(mod.isLikelyMediaPath('F:\\Videos\\demo_clip.mkv'), true)
      assert.equal(mod.isLikelyMediaPath('F:\\Videos\\notes.txt'), false)
      assert.equal(mod.deriveDefaultOutputPath('F:\\Videos\\demo_clip.mp4'), 'F:\\Videos\\demo_clip-restored.mkv')
      assert.equal(mod.deriveDefaultOutputFolder('F:\\Videos\\demo_clip.mp4'), 'F:\\Videos\\nirmal-output')
    })
  })

  it('renders upload buttons, loaded chips, and workflow run actions', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/MediaDropzone.tsx')
      const html = renderToStaticMarkup(
        createElement(mod.MediaDropzone, {
          variant: 'workflow',
          sources: [
            { id: 'src-1', kind: 'file', path: 'F:\\Videos\\sample.mkv' },
            { id: 'src-2', kind: 'directory', path: 'F:\\Videos\\Clips' },
          ],
          modeLabel: 'restore then upscale and subtitle',
          canSubmit: true,
          onBrowseFiles: () => {},
          onBrowseFolder: () => {},
          onAddPaths: () => {},
          onRemoveSource: () => {},
          onClearSources: () => {},
          onSubmitSingle: () => {},
          onSubmitBatch: () => {},
          onOpenQueue: () => {},
        }),
      )

      assert.match(html, /Upload videos for processing/)
      assert.match(html, /Upload videos/)
      assert.match(html, /Add folder/)
      assert.match(html, /Paste path/)
      assert.match(html, /2 sources loaded/)
      assert.match(html, /sample\.mkv/)
      assert.match(html, /MKV/)
      assert.match(html, /DIR/)
      assert.match(html, /Submit batch \(2\)/)
      assert.match(html, /Open Queue/)
    })
  })
})

const FILE_SOURCE: DraftSourceItem = { id: 'src-file', kind: 'file', path: 'F:\\Videos\\sample.mkv' }
const DIR_SOURCE: DraftSourceItem = { id: 'src-dir', kind: 'directory', path: 'F:\\Videos\\Clips' }
const noop = () => {}
const dropzoneHandlers = { onBrowseFiles: noop, onBrowseFolder: noop, onAddPaths: noop }
const runbarHandlers = {
  onRemoveSource: noop,
  onClearSources: noop,
  onSubmitSingle: noop,
  onSubmitBatch: noop,
  onOpenQueue: noop,
}

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

/** Returns the option values of a <select> rendered by SSR; fails the test if the select is absent. */
function selectOptionValues(html: string, selectId: string): string[] {
  const match = html.match(new RegExp(`<select[^>]*id="${escapeRegExp(selectId)}"[^>]*>([\\s\\S]*?)<\\/select>`))
  assert.ok(match, `expected <select id="${selectId}"> to render`)
  return [...match[1]!.matchAll(/<option[^>]*value="([^"]*)"/g)].map((m) => m[1]!)
}

/**
 * Returns the attribute string of the <button> whose trailing text is `label` (optionally wrapped in a span,
 * after any icon markup). The match cannot cross a closing </button>, so it stays scoped to one button.
 */
function buttonAttrs(html: string, label: string): string {
  const match = html.match(new RegExp(`<button([^>]*)>(?:(?!<\\/button>)[\\s\\S])*?${escapeRegExp(label)}(?:<\\/span>)?<\\/button>`))
  assert.ok(match, `expected a button labelled "${label}"`)
  return match[1]!
}

function isDisabled(attrs: string): boolean {
  return /\sdisabled=""/.test(attrs)
}

/** Slices the SSR markup of one studio tab panel, from its id up to the next panel's id. */
function panelSection(html: string, tabId: string, nextTabId: string): string {
  const start = html.indexOf(`id="studio-panel-${tabId}"`)
  const end = html.indexOf(`id="studio-panel-${nextTabId}"`)
  assert.ok(start >= 0 && end > start, `expected studio-panel-${tabId} to precede studio-panel-${nextTabId}`)
  return html.slice(start, end)
}

describe('MediaDropzone variant states', () => {
  it('scan variant empty state offers single-file browse and paste path without folder or batch controls', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/MediaDropzone.tsx')
      const html = renderToStaticMarkup(createElement(mod.MediaDropzone, {
        variant: 'scan',
        sources: [],
        ...dropzoneHandlers,
      }))
      assert.match(html, /class="m3-dropzone-shell m3-dropzone-scan"/)
      assert.match(html, /aria-label="Video media uploader"/)
      assert.match(html, /<h3>Drop a video to scan, or browse from disk<\/h3>/)
      assert.match(html, /Supports MKV, MP4, TS, M2TS, MOV, AVI, and WebM\./)
      assert.match(html, /<span class="m3-dropzone-count-pill">No media loaded<\/span>/)
      assert.match(buttonAttrs(html, 'Browse video…'), /class="m3-btn-primary m3-upload-primary-btn"/)
      assert.match(buttonAttrs(html, 'Paste path'), /aria-expanded="false"/)
      assert.doesNotMatch(html, /Upload videos/)
      assert.doesNotMatch(html, /Add folder/)
      assert.doesNotMatch(html, /m3-dropzone-runbar/)
      assert.doesNotMatch(html, /Loaded media queue/)
      assert.doesNotMatch(html, /<input[^>]*multiple=""/)
      assert.match(html, /<input[^>]*type="file"[^>]*aria-label="Choose video files from disk"/)
      assert.match(html, /accept="[^"]*\.png[^"]*\.jpg[^"]*\.jpeg[^"]*\.webp[^"]*"/)
      assert.match(html, /PNG, JPG, JPEG, and WebP/)
    })
  })

  it('scan variant with one loaded file shows its extension chip and remove control, but never Clear all', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/MediaDropzone.tsx')
      const html = renderToStaticMarkup(createElement(mod.MediaDropzone, {
        variant: 'scan',
        sources: [FILE_SOURCE],
        onRemoveSource: noop,
        onClearSources: noop,
        ...dropzoneHandlers,
      }))
      assert.match(html, /<span class="m3-dropzone-count-pill">1 source loaded<\/span>/)
      assert.match(html, /<span class="m3-dropzone-chips-label">Loaded media queue \(1\)<\/span>/)
      assert.match(html, /<li class="m3-media-chip" title="F:\\Videos\\sample\.mkv">/)
      assert.match(html, /<span class="m3-media-chip-ext">MKV<\/span>/)
      assert.match(html, /<strong>sample\.mkv<\/strong><span>F:\\Videos<\/span>/)
      assert.match(buttonAttrs(html, '×'), /aria-label="Remove sample\.mkv"/)
      assert.doesNotMatch(html, /Clear all/)
    })
  })

  it('scan variant with only a primary path and no discrete sources reports one path loaded', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/MediaDropzone.tsx')
      const html = renderToStaticMarkup(createElement(mod.MediaDropzone, {
        variant: 'scan',
        sources: [],
        primarySourcePath: 'F:\\Videos\\sample.mkv',
        ...dropzoneHandlers,
      }))
      assert.match(html, /<span class="m3-dropzone-count-pill">1 path loaded<\/span>/)
      assert.doesNotMatch(html, /Loaded media queue/)
    })
  })

  it('workflow variant empty state shows upload, folder, and paste controls with both submit actions disabled', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/MediaDropzone.tsx')
      const html = renderToStaticMarkup(createElement(mod.MediaDropzone, {
        variant: 'workflow',
        sources: [],
        canSubmit: true,
        ...dropzoneHandlers,
        ...runbarHandlers,
      }))
      assert.match(html, /class="m3-dropzone-shell m3-dropzone-workflow"/)
      assert.match(html, /<h3>Upload videos for processing<\/h3>/)
      assert.match(html, /<span class="m3-dropzone-count-pill">No media loaded<\/span>/)
      assert.match(buttonAttrs(html, 'Upload videos'), /class="m3-btn-primary m3-upload-primary-btn"/)
      assert.match(buttonAttrs(html, 'Add folder'), /class="m3-btn-tonal"/)
      assert.match(buttonAttrs(html, 'Paste path'), /aria-expanded="false"/)
      assert.match(html, /<input[^>]*multiple=""/)

      const single = buttonAttrs(html, 'Start single job')
      assert.ok(isDisabled(single), 'single job must be disabled with no loaded file')
      assert.match(single, /title="Load exactly 1 video file to run a single job"/)

      const batch = buttonAttrs(html, 'Submit batch (0)')
      assert.ok(isDisabled(batch), 'batch must be disabled with no loaded sources')

      assert.ok(!isDisabled(buttonAttrs(html, 'Open Queue →')), 'Open Queue stays enabled')
      assert.doesNotMatch(html, /Clear all/)
    })
  })

  it('workflow variant with one ready file enables single and batch submit with mode pill', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/MediaDropzone.tsx')
      const html = renderToStaticMarkup(createElement(mod.MediaDropzone, {
        variant: 'workflow',
        sources: [FILE_SOURCE],
        modeLabel: 'restore only',
        canSubmit: true,
        submitBlocker: null,
        ...dropzoneHandlers,
        ...runbarHandlers,
      }))
      assert.match(html, /<span class="m3-dropzone-count-pill">1 source loaded<\/span>/)
      assert.match(html, /<span class="m3-media-chip-ext">MKV<\/span>/)
      assert.match(html, /<span class="m3-runbar-mode-pill">Mode: (?:<!-- -->)?restore only<\/span>/)

      const single = buttonAttrs(html, 'Start single job')
      assert.ok(!isDisabled(single), 'single job must be enabled for one ready file')
      assert.match(single, /title="Start processing this video now"/)

      const batch = buttonAttrs(html, 'Submit batch (1)')
      assert.ok(!isDisabled(batch), 'batch must be enabled with one loaded source')
      assert.match(batch, /title="Submit all loaded sources as a batch"/)
      assert.doesNotMatch(html, /m3-runbar-blocker/)
    })
  })

  it('workflow variant with a file and a directory marks the directory as DIR and blocks single-job submit', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/MediaDropzone.tsx')
      const html = renderToStaticMarkup(createElement(mod.MediaDropzone, {
        variant: 'workflow',
        sources: [FILE_SOURCE, DIR_SOURCE],
        canSubmit: true,
        ...dropzoneHandlers,
        ...runbarHandlers,
      }))
      assert.match(html, /<span class="m3-dropzone-count-pill">2 sources loaded<\/span>/)
      assert.match(html, /<span class="m3-dropzone-chips-label">Loaded media queue \(2\)<\/span>/)
      assert.match(html, /<span class="m3-media-chip-ext m3-media-chip-ext-dir">DIR<\/span>/)
      assert.match(html, /<strong>Clips<\/strong><span>F:\\Videos<\/span>/)
      assert.match(buttonAttrs(html, '×'), /aria-label="Remove sample\.mkv"/)
      assert.match(html, /aria-label="Remove Clips"/)
      assert.ok(!isDisabled(buttonAttrs(html, 'Clear all')), 'Clear all is enabled with more than one source')

      const single = buttonAttrs(html, 'Start single job')
      assert.ok(isDisabled(single), 'single job must be disabled when the loaded set is not exactly one file')
      assert.match(single, /title="Load exactly 1 video file to run a single job"/)

      const batch = buttonAttrs(html, 'Submit batch (2)')
      assert.ok(!isDisabled(batch), 'batch must be enabled for two loaded sources')
    })
  })

  it('workflow variant surfaces the submit blocker and disables both submit actions when not allowed to submit', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/MediaDropzone.tsx')
      const html = renderToStaticMarkup(createElement(mod.MediaDropzone, {
        variant: 'workflow',
        sources: [FILE_SOURCE],
        canSubmit: false,
        submitBlocker: 'Core runtime is offline',
        ...dropzoneHandlers,
        ...runbarHandlers,
      }))
      assert.match(html, /<span class="m3-runbar-blocker">Core runtime is offline<\/span>/)

      const single = buttonAttrs(html, 'Start single job')
      assert.ok(isDisabled(single), 'single job must be disabled while submit is blocked')
      assert.match(single, /title="Core runtime is offline"/)

      const batch = buttonAttrs(html, 'Submit batch (1)')
      assert.ok(isDisabled(batch), 'batch must be disabled while submit is blocked')
      assert.match(batch, /title="Core runtime is offline"/)
    })
  })

  it('overview variant empty state shows upload, folder, and paste controls without a run bar', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/MediaDropzone.tsx')
      const html = renderToStaticMarkup(createElement(mod.MediaDropzone, {
        variant: 'overview',
        sources: [],
        ...dropzoneHandlers,
      }))
      assert.match(html, /class="m3-dropzone-shell m3-dropzone-overview"/)
      assert.match(html, /<h3>Drop video files to start restoring<\/h3>/)
      assert.match(html, /Drag &amp; drop videos from Windows Explorer/)
      assert.match(html, /<span class="m3-dropzone-count-pill">No media loaded<\/span>/)
      assert.match(buttonAttrs(html, 'Upload videos'), /class="m3-btn-primary m3-upload-primary-btn"/)
      assert.match(buttonAttrs(html, 'Add folder'), /class="m3-btn-tonal"/)
      assert.match(buttonAttrs(html, 'Paste path'), /aria-expanded="false"/)
      assert.match(html, /<input[^>]*multiple=""/)
      assert.doesNotMatch(html, /m3-dropzone-runbar/)
      assert.doesNotMatch(html, /Loaded media queue/)
    })
  })

  it('overview variant with loaded sources shows DIR chips, Clear all, and per-chip remove controls', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/MediaDropzone.tsx')
      const html = renderToStaticMarkup(createElement(mod.MediaDropzone, {
        variant: 'overview',
        sources: [FILE_SOURCE, DIR_SOURCE],
        ...dropzoneHandlers,
        ...runbarHandlers,
      }))
      assert.match(html, /<span class="m3-dropzone-count-pill">2 sources loaded<\/span>/)
      assert.match(html, /<span class="m3-media-chip-ext m3-media-chip-ext-dir">DIR<\/span>/)
      assert.match(html, /<span class="m3-media-chip-ext">MKV<\/span>/)
      assert.ok(!isDisabled(buttonAttrs(html, 'Clear all')), 'Clear all is enabled with more than one source')
      assert.match(html, /aria-label="Remove Clips"/)
    })
  })

  it('overview variant never renders submit actions, the Open Queue link, or submit blockers', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/MediaDropzone.tsx')
      const html = renderToStaticMarkup(createElement(mod.MediaDropzone, {
        variant: 'overview',
        sources: [FILE_SOURCE],
        canSubmit: true,
        submitBlocker: 'Core runtime is offline',
        ...dropzoneHandlers,
        ...runbarHandlers,
      }))
      assert.doesNotMatch(html, /Start single job/)
      assert.doesNotMatch(html, /Submit batch/)
      assert.doesNotMatch(html, /Open Queue/)
      assert.doesNotMatch(html, /Core runtime is offline/)
      assert.doesNotMatch(html, /Clear all/)
    })
  })
})

describe('Studio App upload surfaces per tab', () => {
  it('initialTab scan renders the scan dropzone plus inline Browse and Folder controls', async () => {
    await withStudioServer(async (server) => {
      const appMod = await server.ssrLoadModule('/src/App.tsx')
      const App = appMod.default
      const html = renderToStaticMarkup(createElement(App, { initialTab: 'scan' }))
      assert.match(html, /id="studio-tab-scan"[^>]*aria-selected="true"/)

      const scanPanel = panelSection(html, 'scan', 'workflow')
      assert.match(scanPanel, /class="m3-dropzone-shell m3-dropzone-scan"/)
      assert.match(scanPanel, /<h3>Drop a video to scan, or browse from disk<\/h3>/)
      assert.match(buttonAttrs(scanPanel, 'Browse video…'), /m3-upload-primary-btn/)
      assert.match(buttonAttrs(scanPanel, 'Paste path'), /aria-expanded="false"/)
      assert.match(buttonAttrs(scanPanel, 'Browse…'), /class="m3-btn-tonal m3-input-browse-btn"/)
      assert.match(buttonAttrs(scanPanel, 'Folder…'), /class="m3-btn-tonal m3-input-browse-btn"/)
      assert.doesNotMatch(scanPanel, /Upload videos/)
      assert.doesNotMatch(scanPanel, /Add folder/)
      assert.match(scanPanel, /Source video path/)
      assert.match(scanPanel, /Output file path \(later stage\)/)
    })
  })

  it('initialTab workflow renders the workflow dropzone with upload, folder, paste, and disabled run actions', async () => {
    await withStudioServer(async (server) => {
      const appMod = await server.ssrLoadModule('/src/App.tsx')
      const App = appMod.default
      const html = renderToStaticMarkup(createElement(App, { initialTab: 'workflow' }))
      assert.match(html, /id="studio-tab-workflow"[^>]*aria-selected="true"/)

      const workflowPanel = panelSection(html, 'workflow', 'queue')
      assert.match(workflowPanel, /class="m3-dropzone-shell m3-dropzone-workflow"/)
      assert.match(workflowPanel, /<h3>Upload videos for processing<\/h3>/)
      assert.match(buttonAttrs(workflowPanel, 'Upload videos'), /m3-upload-primary-btn/)
      assert.match(buttonAttrs(workflowPanel, 'Add folder'), /class="m3-btn-tonal"/)
      assert.match(buttonAttrs(workflowPanel, 'Paste path'), /aria-expanded="false"/)
      assert.doesNotMatch(workflowPanel, /Browse video…/)
      assert.match(workflowPanel, /Mode: (?:<!-- -->)?upscale only<\/span>/)
      assert.ok(isDisabled(buttonAttrs(workflowPanel, 'Start single job')), 'single job disabled with no sources')
      assert.ok(isDisabled(buttonAttrs(workflowPanel, 'Submit batch (0)')), 'batch disabled with no sources')
      assert.ok(!isDisabled(buttonAttrs(workflowPanel, 'Open Queue →')), 'Open Queue stays enabled')
    })
  })

  it('initialTab overview renders the Pro Studio drop canvas with browse and folder controls', async () => {
    await withStudioServer(async (server) => {
      const appMod = await server.ssrLoadModule('/src/App.tsx')
      const App = appMod.default
      const html = renderToStaticMarkup(createElement(App))
      assert.match(html, /class="pro-studio-workspace"/)
      assert.match(html, /<h2>Drop a video to preview<\/h2>/)
      assert.match(buttonAttrs(html, 'Browse Video'), /class="pro-btn-primary"/)
      assert.match(buttonAttrs(html, 'Add Folder'), /class="pro-btn-tonal"/)
      assert.match(buttonAttrs(html, 'Paste Path'), /class="pro-btn-ghost"/)
      assert.match(html, /accept="[^"]*\.png[^"]*\.jpg[^"]*\.jpeg[^"]*\.webp[^"]*"/)
    })
  })
})

describe('PresetModePanel standalone demosaic selects', () => {
  it('renders the full demosaic control set for restore-only, restore+subtitle, and restore+upscale modes', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/upscale/PresetModePanel.tsx')
      const { PresetModePanel } = mod
      const cases: Array<{ mode: UpscaleMode; notice: RegExp; showsUpscale: boolean }> = [
        { mode: 'restore_only', notice: /<strong>Standalone demosaic \(restore only\)<\/strong>/, showsUpscale: false },
        { mode: 'restore_only_and_subtitle', notice: /<strong>Standalone demosaic \+ subtitles<\/strong>/, showsUpscale: false },
        { mode: 'restore_then_upscale', notice: /<strong>Restore \+ upscale \(unavailable\)<\/strong>/, showsUpscale: true },
      ]
      for (const { mode, notice, showsUpscale } of cases) {
        const html = renderToStaticMarkup(createElement(PresetModePanel, {
          mode,
          settings: createDefaultUpscaleSettings(),
          restorationSettings: DEFAULT_RESTORATION_SETTINGS_V2,
          models: null,
          onModeChange: noop,
          onSettingsChange: noop,
          onRestorationSettingsChange: noop,
        }))
        assert.match(html, notice, `${mode}: notice`)
        assert.deepEqual(selectOptionValues(html, 'nirmal-restoration-model'), ['kiyo-v4', 'kiyo-ltx-v1.2'], `${mode}: model options`)
        assert.deepEqual(
          selectOptionValues(html, 'nirmal-restoration-rescue'),
          ['auto_guided', 'direct_diffusion', 'two_stage'],
          `${mode}: strategy options`,
        )
        assert.deepEqual(selectOptionValues(html, 'nirmal-restoration-sensitivity'), ['normal', 'high'], `${mode}: sensitivity options`)
        assert.deepEqual(
          selectOptionValues(html, 'nirmal-restoration-quant'),
          ['auto', 'fp8', 'int8', 'nf4', 'none'],
          `${mode}: quantization options`,
        )
        assert.match(html, /<option[^>]*value="kiyo-ltx-v1\.2"[^>]*selected=""/, `${mode}: default model selected`)
        if (showsUpscale) {
          assert.match(html, /id="nirmal-upscale-preset"/, `${mode}: upscale preset visible`)
        } else {
          assert.doesNotMatch(html, /id="nirmal-upscale-preset"/, `${mode}: upscale preset hidden`)
        }
      }
    })
  })

  it('omits demosaic model and strategy controls for upscale-only and subtitle-only modes', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/upscale/PresetModePanel.tsx')
      const { PresetModePanel } = mod
      for (const mode of ['upscale_only', 'subtitle_only'] as const) {
        const html = renderToStaticMarkup(createElement(PresetModePanel, {
          mode,
          settings: createDefaultUpscaleSettings(),
          models: null,
          onModeChange: noop,
          onSettingsChange: noop,
        }))
        assert.doesNotMatch(html, /id="nirmal-restoration-model"/, `${mode}: no restoration model select`)
        assert.doesNotMatch(html, /id="nirmal-restoration-rescue"/, `${mode}: no demosaic strategy select`)
        assert.doesNotMatch(html, /id="nirmal-restoration-sensitivity"/, `${mode}: no sensitivity select`)
        assert.doesNotMatch(html, /id="nirmal-restoration-quant"/, `${mode}: no quantization select`)
        assert.doesNotMatch(html, /Standalone demosaic and restoration engine settings/, `${mode}: no restoration grid`)
      }
      const upscaleHtml = renderToStaticMarkup(createElement(PresetModePanel, {
        mode: 'upscale_only',
        settings: createDefaultUpscaleSettings(),
        models: null,
        onModeChange: noop,
        onSettingsChange: noop,
      }))
      assert.match(upscaleHtml, /id="nirmal-upscale-preset"/)
    })
  })

  it('reflects the selected demosaic model in both the option state and the stage description', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/upscale/PresetModePanel.tsx')
      const { PresetModePanel } = mod
      const html = renderToStaticMarkup(createElement(PresetModePanel, {
        mode: 'restore_only',
        settings: createDefaultUpscaleSettings(),
        restorationSettings: { ...DEFAULT_RESTORATION_SETTINGS_V2, model_id: 'kiyo-v4' },
        models: null,
        onModeChange: noop,
        onSettingsChange: noop,
      }))
      assert.match(html, /<option[^>]*value="kiyo-v4"[^>]*selected=""/)
      assert.match(html, /scan → demosaic \(kiyo-v4\) → verify → output verify → assemble/)
      assert.match(html, /No 4× upscaling is applied\./)
    })
  })
})
