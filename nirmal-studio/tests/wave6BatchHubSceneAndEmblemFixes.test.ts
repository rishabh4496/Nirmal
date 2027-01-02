import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, it } from 'node:test'
import { createServer } from 'vite'
import { applyApiV2EventToBatches } from '../src/components/upscale/v2QueueState.ts'
import type { BatchSummaryView } from '../src/components/upscale/types.ts'
import type { ApiV2EventEnvelope } from '../src/components/upscale/v2StreamContract.ts'

const studioRoot = new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')
const read = (relative: string) => readFileSync(`${studioRoot}${relative}`, 'utf8')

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

const BATCH_ID = '11111111-1111-4111-8111-111111111111'
const JOB_1 = '33333333-3333-4333-8333-333333333333'
const JOB_2 = '44444444-4444-4444-8444-444444444444'
const JOB_3 = '55555555-5555-4555-8555-555555555555'
const JOB_NEW = '66666666-6666-4666-8666-666666666666'

function threeItemBatch(): BatchSummaryView {
  return {
    batch_id: BATCH_ID,
    state: 'running',
    accepted_count: 3,
    rejected_count: 0,
    event_cursor: 0,
    output_root: 'C:\\out',
    temp_root: 'C:\\tmp',
    mode: 'upscale_only',
    items: [
      { input: 'C:\\in\\a.mkv', job_id: JOB_1, state: 'queued', error: null, output_root: 'C:\\out', temp_root: 'C:\\tmp' },
      { input: 'C:\\in\\b.mkv', job_id: JOB_2, state: 'running', error: null, output_root: 'C:\\out', temp_root: 'C:\\tmp' },
      { input: 'C:\\in\\c.mkv', job_id: JOB_3, state: 'queued', error: null, output_root: 'C:\\out', temp_root: 'C:\\tmp' },
    ],
  } as unknown as BatchSummaryView
}

function itemEvent(seq: number, input: string, jobId: string, state: string): ApiV2EventEnvelope {
  return {
    protocol_version: 2,
    batch_id: BATCH_ID,
    job_id: jobId,
    seq,
    batch_seq: seq,
    job_seq: null,
    at: '2027-01-02T08:00:00.000Z',
    type: 'batch.item',
    data: { batch_id: BATCH_ID, input, job_id: jobId, state, error: null },
  } as unknown as ApiV2EventEnvelope
}

/** Parses a `#rrggbb` hex color into relative luminance per WCAG 2.x. */
function relativeLuminance(hex: string): number {
  const digits = hex.replace(/^#/, '')
  const channel = (offset: number) => {
    const value = parseInt(digits.slice(offset, offset + 2), 16) / 255
    return value <= 0.03928 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4
  }
  return 0.2126 * channel(0) + 0.7152 * channel(2) + 0.0722 * channel(4)
}

function contrastRatio(a: string, b: string): number {
  const [lighter, darker] = [relativeLuminance(a), relativeLuminance(b)].sort((x, y) => y - x)
  return (lighter! + 0.05) / (darker! + 0.05)
}

describe('W6-UI-01 multi-item batch.item merge keeps sibling rows', () => {
  it('replaces the matched row in place and keeps the other rows of a 3-item batch', () => {
    const before = { [BATCH_ID]: threeItemBatch() }
    const after = applyApiV2EventToBatches(before, itemEvent(1, 'C:\\in\\b.mkv', JOB_2, 'completed'))
    const items = after[BATCH_ID]!.items
    assert.equal(items.length, 3, 'all three sibling rows survive a batch.item update')
    assert.deepEqual(items.map((item) => item.input), ['C:\\in\\a.mkv', 'C:\\in\\b.mkv', 'C:\\in\\c.mkv'])
    assert.equal(items[1]!.state, 'completed')
    assert.equal(items[0]!.state, 'queued')
    assert.equal(items[2]!.state, 'queued')
    assert.equal(items[0], before[BATCH_ID]!.items[0], 'untouched sibling keeps its identity')
  })

  it('appends a new job row without dropping the existing rows', () => {
    const before = { [BATCH_ID]: threeItemBatch() }
    const after = applyApiV2EventToBatches(before, itemEvent(2, 'C:\\in\\d.mkv', JOB_NEW, 'queued'))
    assert.equal(after[BATCH_ID]!.items.length, 4)
    assert.equal(after[BATCH_ID]!.items[3]!.input, 'C:\\in\\d.mkv')
  })

  it('does not duplicate a row when the same item is re-sent', () => {
    const before = { [BATCH_ID]: threeItemBatch() }
    const once = applyApiV2EventToBatches(before, itemEvent(3, 'C:\\in\\c.mkv', JOB_3, 'running'))
    const twice = applyApiV2EventToBatches(once, itemEvent(4, 'C:\\in\\c.mkv', JOB_3, 'completed'))
    assert.equal(twice[BATCH_ID]!.items.length, 3)
    assert.equal(twice[BATCH_ID]!.items[2]!.state, 'completed')
  })
})

describe('W6-UI-02 indeterminate track stays at 40% under reduced motion and lite/gpu-saver', () => {
  const css = read('src/components/upscale/upscale.css')

  it('keeps the static indeterminate segment at 40%, never 100%', () => {
    const rule = /\.nirmal-v2-track-indeterminate-static\s*\{([^}]*)\}/.exec(css)?.[1] ?? ''
    assert.match(rule, /width:\s*40%/)
    assert.doesNotMatch(rule, /width:\s*100%/)
  })

  it('keeps the reduced-motion override at 40%', () => {
    const block = /@media \(prefers-reduced-motion: reduce\)\s*\{\s*\.nirmal-v2-track-indeterminate\s*\{([^}]*)\}/.exec(css)?.[1] ?? ''
    assert.match(block, /width:\s*40%/)
    assert.doesNotMatch(block, /width:\s*100%/)
  })

  it('keeps the lite / motion-off / gpu-saver override at 40%', () => {
    const block = /html\[data-nirmal-gpu-saver='active'\] \.nirmal-v2-track-indeterminate \{([^}]*)\}/.exec(css)?.[1] ?? ''
    assert.match(block, /width:\s*40%/)
    assert.doesNotMatch(block, /width:\s*100%/)
    assert.match(css, /html\[data-nirmal-lite='on'\] \.nirmal-v2-track-indeterminate,/)
    assert.match(css, /html\[data-nirmal-motion='off'\] \.nirmal-v2-track-indeterminate,/)
  })
})

describe('W6-UI-03 unknown-total downloads render indeterminate', () => {
  it('normalizes an active download with no total to an indeterminate entry with its byte count', async () => {
    await withStudioServer(async (server) => {
      const { normalizeHubItem } = await server.ssrLoadModule('/src/lib/modelHubClient.ts')
      const entry = normalizeHubItem({
        model_id: 'unknown-size',
        display_name: 'Unknown size',
        download: { state: 'downloading', bytes_done: 620, bytes_total: null, percent: null },
      })
      assert.equal(entry.download_state, 'downloading')
      assert.equal(entry.download_indeterminate, true)
      assert.equal(entry.download_bytes_done, 620)
    })
  })

  it('keeps a known-total download determinate', async () => {
    await withStudioServer(async (server) => {
      const { normalizeHubItem } = await server.ssrLoadModule('/src/lib/modelHubClient.ts')
      const entry = normalizeHubItem({
        model_id: 'known-size',
        display_name: 'Known size',
        download: { state: 'downloading', bytes_done: 500, bytes_total: 1000 },
      })
      assert.equal(entry.download_indeterminate, false)
      assert.equal(entry.download_percent, 50)
    })
  })

  it('renders a progress bar without a value and a Downloading… status for an unknown total', async () => {
    await withStudioServer(async (server) => {
      const { normalizeHubItem } = await server.ssrLoadModule('/src/lib/modelHubClient.ts')
      const { ModelHubCardList } = await server.ssrLoadModule('/src/drawers/ModelHubCardList.tsx')
      const model = normalizeHubItem({
        model_id: 'unknown-size',
        display_name: 'Unknown size',
        download: { state: 'downloading', bytes_done: 620, bytes_total: null, percent: null },
      })
      const html = renderToStaticMarkup(createElement(ModelHubCardList, {
        models: [model], busyId: null, onDownload() {}, onCancel() {}, onAdopt() {},
      }))
      assert.match(html, /<progress[^>]*aria-label="Unknown size download progress"/)
      assert.doesNotMatch(html, /<progress[^>]*value=/)
      assert.match(html, /Downloading….*downloaded/)
      assert.doesNotMatch(html, /Downloading… 0%/)
    })
  })

  it('keeps the determinate progress value for a known-total download', async () => {
    await withStudioServer(async (server) => {
      const { normalizeHubItem } = await server.ssrLoadModule('/src/lib/modelHubClient.ts')
      const { ModelHubCardList } = await server.ssrLoadModule('/src/drawers/ModelHubCardList.tsx')
      const model = normalizeHubItem({
        model_id: 'known-size',
        display_name: 'Known size',
        download: { state: 'downloading', bytes_done: 500, bytes_total: 1000 },
      })
      const html = renderToStaticMarkup(createElement(ModelHubCardList, {
        models: [model], busyId: null, onDownload() {}, onCancel() {}, onAdopt() {},
      }))
      assert.match(html, /<progress[^>]*value="50"/)
      assert.match(html, /Downloading 50%/)
    })
  })
})

describe('W6-UI-04 / 05 / 08 ModelHubDrawer focus, poll guard and weight-root handling', () => {
  const drawer = read('src/drawers/ModelHubDrawer.tsx')

  it('W6-UI-04: focuses Not now on open, links the body with aria-describedby, and returns focus to the trigger', () => {
    assert.match(drawer, /aria-describedby=\{licenseBodyId\}/)
    assert.match(drawer, /<p className="op-hub-note" id=\{licenseBodyId\}>/)
    assert.match(drawer, /ref=\{notNowRef\}/)
    assert.match(drawer, /if \(pending\) \{\s*notNowRef\.current\?\.focus\(\)/)
    assert.match(drawer, /returnFocusRef\.current = document\.activeElement/)
    assert.match(drawer, /if \(target\?\.isConnected\) target\.focus\(\)/)
  })

  it('W6-UI-04: Escape dismisses the license prompt first and only closes the drawer when none is open', () => {
    assert.match(drawer, /if \(event\.key === 'Escape'\) \{\s*if \(pendingRef\.current\) setPending\(null\)\s*else onClose\(\)/)
  })

  it('W6-UI-05: a monotonic generation guards refresh, run and the poll', () => {
    assert.match(drawer, /const generationRef = useRef\(0\)/)
    assert.match(drawer, /const generation = \+\+generationRef\.current/)
    assert.match(drawer, /if \(generation !== generationRef\.current\) return/)
    assert.match(drawer, /generationRef\.current \+= 1\s*\n\s*setBusyId\(id\)/)
    assert.match(drawer, /const generation = generationRef\.current/)
    assert.match(drawer, /if \(generation !== generationRef\.current\) break/)
  })

  it('W6-UI-08: skips a duplicate weight folder with a notice, case-insensitively on Windows', () => {
    assert.match(drawer, /\/Windows\/i\.test\(navigator\.userAgent\)/)
    assert.match(drawer, /path\.trim\(\)\.toLowerCase\(\)/)
    assert.match(drawer, /That folder is already a weights folder\. Nothing was changed\./)
  })

  it('W6-UI-08: calls onCoreRestart right after the save, before the readback that may throw', () => {
    const body = /const persistRoots = [\s\S]*?\r?\n  \}\)\r?\n/.exec(drawer)?.[0] ?? ''
    assert.ok(body.length > 0, 'persistRoots body found')
    const save = body.indexOf('await saveWeightRoots(next)')
    const restart = body.indexOf('onCoreRestart()')
    const readback = body.indexOf('await getWeightRoots()')
    assert.ok(save >= 0 && restart > save && readback > restart, 'save, then restart, then readback')
  })
})

describe('W6-UI-06 / 07 TopBarGpuPill zero-VRAM and rung gate', () => {
  it('W6-UI-06: a zero VRAM total is reported as unknown, never as 0.0 / 0.0 GB', async () => {
    await withStudioServer(async (server) => {
      const { getGpuDeviceSnapshot, getTopBarGpuLabel, formatGpuGigabytes } = await server.ssrLoadModule('/src/components/TopBarGpuPill.tsx')
      const gpu = getGpuDeviceSnapshot({ gpus: [{ name: 'NVIDIA GeForce RTX 3060', vram_total_bytes: 0, vram_free_bytes: 0 }] })
      assert.equal(gpu?.totalBytes, null)
      assert.equal(formatGpuGigabytes(gpu?.totalBytes ?? null), 'Unavailable')
      const label = getTopBarGpuLabel({
        connection: { connected: true, port: 43127, sessionToken: 'tok', statusMessage: 'Connected' },
        health: { http_ready: true, processing_workers_ready: true },
        gpu,
      })
      assert.doesNotMatch(label, /0\.0 \/ 0\.0 GB/)
    })
  })

  it('W6-UI-06: a zero preflight total renders no VRAM fraction', async () => {
    await withStudioServer(async (server) => {
      const { getTopBarGpuLabel } = await server.ssrLoadModule('/src/components/TopBarGpuPill.tsx')
      const label = getTopBarGpuLabel({
        connection: { connected: true, port: 43127, sessionToken: 'tok', statusMessage: 'Connected' },
        health: { http_ready: true, processing_workers_ready: true },
        preflight: { device_name: 'NVIDIA GeForce RTX 3060', vram_total_mb: 0, vram_free_mb: 0 } as never,
      })
      assert.doesNotMatch(label, /0\.0 \/ 0\.0 GB/)
    })
  })

  it('W6-UI-07: the rung chip is hidden while Core HTTP is not ready, like the label', async () => {
    await withStudioServer(async (server) => {
      const { TopBarGpuPill, GPU_RUNG_LABELS } = await server.ssrLoadModule('/src/components/TopBarGpuPill.tsx')
      const rungKey = Object.keys(GPU_RUNG_LABELS)[0]
      const ladder = { active_rung: rungKey, device_name: 'NVIDIA GeForce RTX 3060', vram_total_mb: 12288, vram_free_mb: 8192 } as never
      const connection = { connected: true, port: 43127, sessionToken: 'tok', statusMessage: 'Connected' }
      const offline = renderToStaticMarkup(createElement(TopBarGpuPill, {
        connection, health: { http_ready: false }, preflight: ladder, selfPoll: false,
      }))
      assert.doesNotMatch(offline, /class="nrm-gpu-rung/)
      const ready = renderToStaticMarkup(createElement(TopBarGpuPill, {
        connection, health: { http_ready: true, processing_workers_ready: true }, preflight: ladder, selfPoll: false,
      }))
      assert.match(ready, /class="nrm-gpu-rung/)
    })
  })
})

describe('W6-UI-09 / 12 StudioEmblem light strokes and dt-based throttled spin', () => {
  const emblem = read('src/components/StudioEmblem.tsx')

  it('W6-UI-09: every light-theme stroke is at least 3:1 against #f3f5f8', () => {
    const block = /const LIGHT_STROKES[\s\S]*?\n\}/.exec(emblem)?.[0] ?? ''
    const colors = [...block.matchAll(/color: 0x([0-9a-f]{6})/gi)].map((match) => `#${match[1]}`)
    assert.equal(colors.length, 4, 'four light strokes defined')
    for (const color of colors) {
      assert.ok(contrastRatio(color, '#f3f5f8') >= 3, `${color} contrast ${contrastRatio(color, '#f3f5f8').toFixed(2)} >= 3`)
    }
  })

  it('W6-UI-09: the emblem reads the frosted-silica theme from the theme store itself', () => {
    assert.match(emblem, /useThemeStore\(\(state\) => state\.theme\) === 'frosted-silica'/)
  })

  it('W6-UI-12: rotation steps by elapsed seconds and draws at most ~30 fps', () => {
    assert.match(emblem, /const FRAME_INTERVAL_MS = 32/)
    assert.match(emblem, /nowMs - lastStepMs < FRAME_INTERVAL_MS/)
    assert.match(emblem, /outer\.rotation\.y \+= SPIN\.outerY \* dt/)
    assert.doesNotMatch(emblem, /rotation\.y \+= 0\.0025/)
    // SPIN rates equal the former per-frame steps at 60 Hz (0.0025 * 60 = 0.15 rad/s).
    assert.match(emblem, /outerY: 0\.15/)
  })
})

describe('W6-UI-10 / 11 Scene buffer reallocation and DPR follow', () => {
  const scene = read('src/scene/Scene.tsx')

  it('W6-UI-10: the 2D fallback writes canvas.width/height only on a real change', () => {
    assert.match(scene, /if \(canvas\.width !== bufferW\) canvas\.width = bufferW/)
    assert.match(scene, /if \(canvas\.height !== bufferH\) canvas\.height = bufferH/)
    assert.doesNotMatch(scene, /\n\s*canvas\.width = Math\.max/)
  })

  it('W6-UI-11: DPR changes re-apply the pixel ratio with the unchanged 1.5 cap', () => {
    assert.match(scene, /window\.addEventListener\('resize', onDprChange\)/)
    assert.match(scene, /window\.removeEventListener\('resize', onDprChange\)/)
    assert.match(scene, /renderer\?\.setPixelRatio\(Math\.min\(1\.5, appliedDpr\)\)/)
  })
})

describe('Line caps for the components touched in this wave', () => {
  for (const file of [
    'src/components/TopBarGpuPill.tsx',
    'src/drawers/ModelHubDrawer.tsx',
    'src/drawers/ModelHubCardList.tsx',
    'src/components/StudioEmblem.tsx',
    'src/layout/TopBar.tsx',
    'src/scene/Scene.tsx',
  ]) {
    it(`${file} stays under 350 lines`, () => {
      // Count newline-terminated lines, the same figure `wc -l` reports.
      const lines = read(file).split('\n').length - 1
      assert.ok(lines < 350, `${file} has ${lines} lines`)
    })
  }
})
