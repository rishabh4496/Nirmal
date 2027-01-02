import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, it } from 'node:test'
import { fileURLToPath } from 'node:url'
import { createServer } from 'vite'
import { validateLocalOutputFilePath } from '../src/components/upscale/outputPathValidation.ts'
import { mergeBatchSnapshot } from '../src/components/upscale/v2QueueState.ts'
import {
  createDefaultOutputSettings,
  createDefaultUpscaleSettings,
} from '../src/components/upscale/types.ts'
import { CURRENT_APP_VERSION } from '../src/lib/updaterClient.ts'

const studioRoot = fileURLToPath(new URL('..', import.meta.url))
const repoRoot = fileURLToPath(new URL('../..', import.meta.url))

async function withStudioServer<T>(fn: (server: Awaited<ReturnType<typeof createServer>>) => Promise<T>): Promise<T> {
  const server = await createServer({
    root: studioRoot,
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

describe('SPEC-UI component and stylesheet bugfixes', () => {
  it('SPEC-UI-01 & 02: renders determinate scaleX fill width and compositor-only indeterminate animation', () => {
    const css = readFileSync(`${studioRoot}src/components/upscale/upscale.css`, 'utf8')
    const fillRule = /\.nirmal-v2-track-fill\s*\{([^}]*)\}/.exec(css)?.[1] ?? ''
    assert.match(fillRule, /width:\s*100%/)
    assert.match(fillRule, /inset:\s*0\s*;/)
    assert.match(fillRule, /transform-origin:\s*left center/)

    const indeterminateRule = /\.nirmal-v2-track-indeterminate\s*\{([^}]*)\}/.exec(css)?.[1] ?? ''
    assert.doesNotMatch(indeterminateRule, /display:\s*none/)
    assert.match(indeterminateRule, /animation:\s*nirmal-v2-indeterminate/)
    assert.match(css, /@keyframes nirmal-v2-indeterminate[\s\S]*translate3d\(/)
  })

  it('SPEC-UI-03 & 30: uses totalBytes for VRAM denominator and wires aria-controls/id on TopBarGpuPill', async () => {
    await withStudioServer(async (server) => {
      const { TopBarGpuPill, getGpuDeviceSnapshot, getTopBarGpuLabel } = await server.ssrLoadModule('/src/components/TopBarGpuPill.tsx')
      const gib = 1024 ** 3
      const gpu = getGpuDeviceSnapshot({
        gpus: [{ name: 'NVIDIA GeForce RTX 3060', vram_total_bytes: 12 * gib, vram_free_bytes: 8 * gib }],
      })
      const label = getTopBarGpuLabel({
        connection: { connected: true, port: 43127, sessionToken: 'tok', statusMessage: 'Connected' },
        health: { http_ready: true, processing_workers_ready: true },
        gpu,
      })
      assert.equal(label, 'RTX 3060 · 4.0 / 12.0 GB')

      const html = renderToStaticMarkup(createElement(TopBarGpuPill, {
        connection: { connected: true, port: 43127, sessionToken: 'tok', statusMessage: 'Connected' },
        health: { http_ready: true, processing_workers_ready: true },
        capabilities: { gpus: [{ name: 'NVIDIA GeForce RTX 3060', vram_total_bytes: 12 * gib, vram_free_bytes: 8 * gib }] },
      }))
      assert.match(html, /RTX 3060 · 4\.0 \/ 12\.0 GB/)
      assert.match(html, /aria-controls="[^"]+"/)
    })
  })

  it('SPEC-UI-04 & 26: defines --op-compare-stroke for dark and frosted-silica themes and preserves --op-grain-tile', () => {
    const tokens = readFileSync(`${studioRoot}src/styles/tokens.css`, 'utf8')
    const compare = readFileSync(`${studioRoot}src/styles/compare.css`, 'utf8')
    const paint = readFileSync(`${studioRoot}src/styles/paint.css`, 'utf8')
    assert.match(tokens, /--op-grain-tile:/)
    assert.match(tokens, /--op-compare-stroke:\s*#f8fafc;/)
    assert.match(tokens, /--op-compare-stroke:\s*#0b1220;/)
    assert.match(compare, /\.op-divider::before\s*\{[^}]*var\(--op-compare-stroke\)/)
    assert.match(compare, /\.op-split-handle\s*\{[^}]*var\(--op-compare-stroke\)/)
    assert.match(compare, /\.op-loupe\s*\{[^}]*var\(--op-compare-stroke\)/)
    assert.match(paint, /\.op-brush-ring\[data-erase='true'\]\s*\{[^}]*var\(--op-compare-stroke\)/)
  })

  it('SPEC-UI-05: distinguishes cancelling from non-destructive stopping in ITEM_STATE_DISPLAY', async () => {
    await withStudioServer(async (server) => {
      const { ITEM_STATE_DISPLAY } = await server.ssrLoadModule('/src/components/upscale/V2ProgressBar.tsx')
      assert.equal(ITEM_STATE_DISPLAY.stopping.label, 'Stopping')
      assert.equal(ITEM_STATE_DISPLAY.cancelling.label, 'Cancelling')
    })
  })

  it('SPEC-UI-06: counts paused, stopping, stopped, cancelling, and skipped in accepted_count', () => {
    const merged = mergeBatchSnapshot(undefined, {
      batch_id: '11111111-1111-4111-8111-111111111111',
      state: 'running',
      event_cursor: 1,
      counts: {
        queued: 1,
        active: 1,
        paused: 2,
        stopping: 1,
        stopped: 3,
        cancelling: 1,
        completed: 4,
        failed: 1,
        cancelled: 1,
        skipped: 2,
        rejected: 1,
      },
      items: [],
    })
    assert.equal(merged.accepted_count, 17)
    assert.equal(merged.rejected_count, 1)
  })

  it('SPEC-UI-07..10 & 28: expands allowed media extensions, preserves image extensions, and guards drag/manual paths', async () => {
    for (const ext of ['.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff', '.mpg', '.mpeg', '.vob', '.flv']) {
      const res = validateLocalOutputFilePath(`C:\\out\\sample${ext}`, { allowedRoot: 'C:\\out' })
      assert.equal(res.valid, true, `expected ${ext} to be accepted`)
    }

    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/MediaDropzone.tsx')
      assert.equal(mod.deriveDefaultOutputPath('F:\\Images\\photo.png'), 'F:\\Images\\photo-restored.png')
      assert.equal(mod.deriveDefaultOutputPath('F:\\Images\\photo.JPG'), 'F:\\Images\\photo-restored.JPG')
      assert.equal(mod.deriveDefaultOutputPath('F:\\Videos\\clip.mp4'), 'F:\\Videos\\clip-restored.mkv')
    })

    const dropzoneSrc = readFileSync(`${studioRoot}src/components/MediaDropzone.tsx`, 'utf8')
    assert.match(dropzoneSrc, /event\.currentTarget\.contains\(related\)/)
    assert.match(dropzoneSrc, /isLikelyMediaPath\(trimmed\)/)
  })

  it('SPEC-UI-17, 18, 22, 23, 24, 25, 31, 33: main imports, update banner, plan panel, prefs, splash, icon, bootstrap', async () => {
    const mainSrc = readFileSync(`${studioRoot}src/main.tsx`, 'utf8')
    assert.match(mainSrc, /import '\.\/index\.css'/)
    assert.doesNotMatch(mainSrc, /import '\.\/styles\//)

    const bannerSrc = readFileSync(`${studioRoot}src/components/UpdateNotificationBanner.tsx`, 'utf8')
    assert.match(bannerSrc, /CURRENT_APP_VERSION/)
    assert.doesNotMatch(bannerSrc, /'1\.4\.0'/)
    assert.match(bannerSrc, /transform:\s*`scaleX\(/)

    const appCss = readFileSync(`${studioRoot}src/styles/app.css`, 'utf8')
    assert.match(appCss, /\.nrm-update-banner\s*\{/)
    assert.match(appCss, /\.nrm-update-progress-fill\s*\{[^}]*transform-origin:\s*left center/)
    assert.match(appCss, /@keyframes nrm-update-indeterminate/)

    await withStudioServer(async (server) => {
      const { UpdateNotificationBanner } = await server.ssrLoadModule('/src/components/UpdateNotificationBanner.tsx')
      const bannerHtml = renderToStaticMarkup(createElement(UpdateNotificationBanner, {
        checkResult: {
          status: 'update_available',
          current_version: undefined as unknown as string,
          target_version: '9.9.9',
          release_notes: null,
          published_at: null,
          download_url: null,
          sha256: null,
          size_bytes: null,
          should_notify: true,
          snoozed_until: null,
          checked_at: null,
          message: null,
          error: null,
        },
      }))
      assert.ok(bannerHtml.includes(`v${CURRENT_APP_VERSION}`))

      const { ExecutionPlanPanel } = await server.ssrLoadModule('/src/components/upscale/ExecutionPlanPanel.tsx')
      const restorePlanHtml = renderToStaticMarkup(createElement(ExecutionPlanPanel, {
        mode: 'restore_only',
        upscale: createDefaultUpscaleSettings(),
        output: { ...createDefaultOutputSettings(), splice_mode: 'smart_gop' },
        sourceCount: 1,
        recursive: false,
        capabilities: { state: 'pending' },
      }))
      assert.match(restorePlanHtml, /Restoration profile/)
      assert.match(restorePlanHtml, /Splice mode:\s*smart gop/)
      assert.doesNotMatch(restorePlanHtml, /Profile:\s*auto/)
    })

    const prefsSrc = readFileSync(`${studioRoot}src/components/StudioPreferencesPanel.tsx`, 'utf8')
    assert.match(prefsSrc, /window\.removeEventListener\('nirmal:open-style-settings',\s*onOpenStyleSettings\)[\s\S]*?\},\s*\[variant\]\)/)
    assert.match(prefsSrc, /preferencesRef\.current/)

    const splashSrc = readFileSync(`${studioRoot}splash/splash.ts`, 'utf8')
    assert.match(splashSrc, /clearTimers\(\)/)
    assert.match(splashSrc, /await invoke\('complete_splash_transition'\)\s*[\r\n]+\s*if \(unlistenMilestones\)/)

    const iconsSrc = readFileSync(`${studioRoot}src/components/StudioIcons.tsx`, 'utf8')
    assert.match(iconsSrc, /export function IconSettings[\s\S]*?cx="12" cy="12"/)
    assert.doesNotMatch(iconsSrc, /export function IconSettings[\s\S]*?translate\(-1 -1\)/)

    const psSrc = readFileSync(`${repoRoot}scripts/bootstrap_cuda_env.ps1`, 'utf8')
    assert.match(psSrc, /\[switch\]\$RecreateVenv/)
    assert.match(psSrc, /if \(\$RecreateVenv\)/)
  })
})
