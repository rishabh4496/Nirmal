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

function item(
  modelId: string,
  state: string,
  bytesDone: number | null,
  bytesTotal: number | null,
  extra: { reason?: string; reasonCode?: string } = {},
) {
  return {
    modelId,
    label: modelId,
    sizeLabel: bytesTotal === null ? 'Size not reported' : `${bytesTotal} B`,
    download: {
      state,
      bytes_done: bytesDone,
      bytes_total: bytesTotal,
      percent: bytesTotal && bytesDone !== null ? (bytesDone / bytesTotal) * 100 : null,
      reason: extra.reason ?? null,
      reason_code: extra.reasonCode ?? null,
    },
  }
}

describe('InstallerModelProgress', () => {
  it('calculates per-model and byte-weighted aggregate progress from known totals', async () => {
    await withStudioServer(async (server) => {
      const {
        getInstallerModelProgressMetrics,
        formatInstallerTransferRate,
        summarizeInstallerProgress,
      } = await server.ssrLoadModule('/src/components/InstallerModelProgress.tsx')
      const models = [item('one', 'downloading', 250, 1_000), item('two', 'downloading', 1_000, 2_000)]
      const rates = new Map([['one', 512], ['two', 1_024]])

      assert.equal(getInstallerModelProgressMetrics(models[0]).percent, 25)
      assert.equal(getInstallerModelProgressMetrics(models[1]).percent, 50)
      assert.equal(summarizeInstallerProgress(models, rates).percent, (1_250 / 3_000) * 100)
      assert.equal(summarizeInstallerProgress(models, rates).transferRateBytesPerSecond, 1_536)
      assert.equal(formatInstallerTransferRate(1_536), '1.5 KB/s')

      const html = renderToStaticMarkup(createElement(
        (await server.ssrLoadModule('/src/components/InstallerModelProgress.tsx')).InstallerModelProgress,
        { models },
      ))
      assert.match(html, /aria-label="one download progress"[^>]*aria-valuenow="25"/)
      assert.match(html, /aria-label="two download progress"[^>]*aria-valuenow="50"/)
      assert.match(html, /aria-label="Overall model download progress"[^>]*aria-valuenow="41\.666/)
    })
  })

  it('reports zero, one, and multiple active models against the selected total', async () => {
    await withStudioServer(async (server) => {
      const { InstallerModelProgress, summarizeInstallerProgress } = await server.ssrLoadModule(
        '/src/components/InstallerModelProgress.tsx',
      )
      assert.equal(summarizeInstallerProgress([]).activeCount, 0)
      assert.equal(summarizeInstallerProgress([item('one', 'downloading', 0, null)]).activeCount, 1)

      const models = [
        item('one', 'downloading', 10, 100),
        item('two', 'verifying', 100, 100),
        item('three', 'idle', 0, null),
      ]
      const summary = summarizeInstallerProgress(models)
      assert.equal(summary.activeCount, 2)
      assert.equal(summary.modelCount, 3)

      const html = renderToStaticMarkup(createElement(InstallerModelProgress, { models }))
      assert.match(html, /2 active \/ 3 selected/)
      const emptyHtml = renderToStaticMarkup(createElement(InstallerModelProgress, { models: [] }))
      assert.match(emptyHtml, /0 active \/ 0 selected/)
      assert.match(emptyHtml, /No models selected/)
    })
  })

  it('marks the aggregate complete when every selected model verifies, even if exact totals were not reported', async () => {
    await withStudioServer(async (server) => {
      const { InstallerModelProgress } = await server.ssrLoadModule(
        '/src/components/InstallerModelProgress.tsx',
      )
      const html = renderToStaticMarkup(createElement(InstallerModelProgress, {
        models: [item('done-a', 'completed', null, null), item('done-b', 'completed', null, null)],
      }))
      assert.match(html, /aria-label="Overall model download progress"[^>]*aria-valuenow="100"/)
      assert.match(html, /All selected models are installed and verified/)
    })
  })

  it('calculates throughput from monotonic byte deltas and resets on stale, rollback, or phase change', async () => {
    await withStudioServer(async (server) => {
      const { InstallerDownloadRateTracker } = await server.ssrLoadModule(
        '/src/components/InstallerModelProgress.tsx',
      )
      const tracker = new InstallerDownloadRateTracker()
      assert.equal(tracker.sample([item('model', 'downloading', 0, 10_000)], 1_000).get('model'), null)
      assert.equal(tracker.sample([item('model', 'downloading', 2_048, 10_000)], 3_000).get('model'), 1_024)
      assert.equal(tracker.sample([item('model', 'downloading', 2_048, 10_000)], 8_000).get('model'), null)
      assert.equal(tracker.sample([item('model', 'downloading', 100, 10_000)], 9_000).get('model'), null)
      assert.equal(tracker.sample([item('model', 'verifying', 10_000, 10_000)], 10_000).has('model'), false)
      assert.equal(tracker.sample([item('model', 'downloading', 10_000, 10_000)], 11_000).get('model'), null)
    })
  })

  it('shows ETA only when remaining bytes and a positive measured rate are available', async () => {
    await withStudioServer(async (server) => {
      const { calculateDownloadEtaSeconds, formatInstallerEta } = await server.ssrLoadModule(
        '/src/components/InstallerModelProgress.tsx',
      )
      assert.equal(calculateDownloadEtaSeconds(10_000, 2_000, 2_000), 4)
      assert.equal(calculateDownloadEtaSeconds(null, 2_000, 2_000), null)
      assert.equal(calculateDownloadEtaSeconds(10_000, 2_000, null), null)
      assert.equal(calculateDownloadEtaSeconds(10_000, 2_000, 0), null)
      assert.equal(formatInstallerEta(4), '<1 min')
      assert.equal(formatInstallerEta(3_600), '1 hr')
    })
  })

  it('keeps verification separate from transfer speed and ETA', async () => {
    await withStudioServer(async (server) => {
      const { InstallerModelProgress, summarizeInstallerProgress } = await server.ssrLoadModule(
        '/src/components/InstallerModelProgress.tsx',
      )
      const models = [item('verifier', 'verifying', 500, 500)]
      const summary = summarizeInstallerProgress(models, new Map([['verifier', 900]]))
      assert.equal(summary.transferRateBytesPerSecond, null)
      assert.equal(summary.etaSeconds, null)

      const html = renderToStaticMarkup(createElement(InstallerModelProgress, { models }))
      assert.match(html, /Verifying SHA-256/)
      assert.match(html, /transfer speed and ETA are paused/)
      assert.match(html, /Speed: paused during verification/)
      assert.match(html, /ETA: unavailable during verification/)
      assert.doesNotMatch(html, /900 B\/s/)
    })
  })

  it('renders clear failure details and a retry action for failed downloads', async () => {
    await withStudioServer(async (server) => {
      const { InstallerModelProgress } = await server.ssrLoadModule(
        '/src/components/InstallerModelProgress.tsx',
      )
      const html = renderToStaticMarkup(createElement(InstallerModelProgress, {
        models: [item('broken', 'failed', 200, 1_000, {
          reasonCode: 'artifact_hash_mismatch',
          reason: 'SHA-256 verification did not match.',
        })],
        onRetry: () => undefined,
      }))
      assert.match(html, /Download failed: artifact_hash_mismatch: SHA-256 verification did not match\./)
      assert.match(html, /Review the issue, then retry\./)
      assert.match(html, /aria-label="Retry download for broken"/)
      assert.match(html, />Retry<\/button>/)
    })
  })

  it('keeps initializing downloads indeterminate even if an untrusted percent is present', async () => {
    await withStudioServer(async (server) => {
      const { InstallerModelProgress, getInstallerModelProgressMetrics } = await server.ssrLoadModule(
        '/src/components/InstallerModelProgress.tsx',
      )
      const model = {
        ...item('unknown', 'downloading', 620, null),
        download: { state: 'downloading', bytes_done: 620, bytes_total: null, percent: 62 },
      }
      assert.equal(getInstallerModelProgressMetrics(model).percent, null)
      const html = renderToStaticMarkup(createElement(InstallerModelProgress, { models: [model] }))
      assert.match(html, /unknown download size is not yet known/)
      assert.doesNotMatch(html, /aria-label="unknown download progress"[^>]*aria-valuenow=/)
    })
  })

  it('uses unique accessible heading ids when multiple dashboards render together', async () => {
    await withStudioServer(async (server) => {
      const { InstallerModelProgress } = await server.ssrLoadModule(
        '/src/components/InstallerModelProgress.tsx',
      )
      const html = renderToStaticMarkup(createElement('div', null,
        createElement(InstallerModelProgress, { models: [] }),
        createElement(InstallerModelProgress, { models: [] }),
      ))
      const ids = [...html.matchAll(/id="(installer-model-progress-[^"]+)"/g)].map((match) => match[1])
      assert.equal(ids.length, 2)
      assert.notEqual(ids[0], ids[1])
    })
  })
})
