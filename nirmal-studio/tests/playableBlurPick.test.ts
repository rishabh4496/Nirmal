import assert from 'node:assert/strict'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, it } from 'node:test'
import { createServer } from 'vite'
import {
  DEFAULT_RESTORATION_SETTINGS_V2,
  identifyArtifactAtPoint,
  parseIdentifiedArtifactPointResult,
  type ArtifactSampleReport,
  type IdentifiedArtifactPointResult,
} from '../src/lib/upscaleApiV2.ts'
import {
  createDefaultOutputSettings,
  createDefaultSubtitleWorkflowSettings,
  createDefaultUpscaleSettings,
  type DraftSourceItem,
} from '../src/components/upscale/types.ts'
import type { CoreConnection } from '../src/lib/coreClient.ts'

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

const PNG_CROP = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO7+8b8AAAAASUVORK5CYII='

const MATCHED_RESULT: IdentifiedArtifactPointResult = {
  matched: true,
  artifact_type: 'coarse_block_mosaic',
  label: 'Coarse Block Mosaic',
  description: 'Large square pixelation censorship blocks.',
  target_span_kind: 'mosaic',
  confidence: 0.94,
  box: [320, 180, 640, 420],
  frame_width: 1920,
  frame_height: 1080,
  frame_index: 120,
  crop_data_url: PNG_CROP,
  message: 'Detected Coarse Block Mosaic at clicked point.',
}

const UNMATCHED_RESULT: IdentifiedArtifactPointResult = {
  matched: false,
  artifact_type: null,
  label: null,
  description: null,
  target_span_kind: null,
  confidence: null,
  box: null,
  frame_width: 1920,
  frame_height: 1080,
  frame_index: 120,
  crop_data_url: null,
  message: 'No mosaic or blur detected at that spot.',
}

const SAMPLE_REPORT: ArtifactSampleReport = {
  source_path: 'F:\\Videos\\demo.mkv',
  duration_sec: 45,
  fps: 30,
  width: 1920,
  height: 1080,
  sampled_frame_count: 8,
  sampled_indices: [120, 400],
  detected_types: [
    {
      id: 'coarse_block_mosaic',
      label: 'Coarse Block Mosaic',
      description: 'Large square pixelation censorship blocks.',
      category: 'mosaic',
      target_span_kind: 'mosaic',
      default_selected: true,
      count: 2,
      max_confidence: 0.94,
      avg_confidence: 0.91,
      sample_frames: [
        {
          frame_index: 120,
          timestamp_sec: 4.0,
          confidence: 0.94,
          box: [320, 180, 640, 420],
          crop_data_url: PNG_CROP,
        },
        {
          frame_index: 400,
          timestamp_sec: 13.33,
          confidence: 0.88,
          box: [500, 200, 800, 480],
          crop_data_url: PNG_CROP,
        },
      ],
    },
  ],
  all_catalog_types: [],
  summary_message: 'Detected 1 artifact type.',
}

describe('identifyArtifactAtPoint client', () => {
  it('posts { path, frame_index, x_norm, y_norm } with Bearer auth using { baseUrl, token } and parses matched response', async () => {
    const calls: Array<{ url: string; init: RequestInit }> = []
    const fetchImpl = (async (input: string | URL | Request, init?: RequestInit) => {
      calls.push({ url: String(input), init: init ?? {} })
      return new Response(JSON.stringify(MATCHED_RESULT), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    }) as unknown as typeof fetch

    const result = await identifyArtifactAtPoint(
      { baseUrl: 'http://127.0.0.1:43127', token: 'secret-token-abc' },
      {
        path: 'F:\\Videos\\clip.mkv',
        frameIndex: 120,
        xNorm: 0.25,
        yNorm: 0.35,
        fetchImpl,
      },
    )

    assert.equal(calls.length, 1)
    assert.equal(calls[0]!.url, 'http://127.0.0.1:43127/api/v1/preview/identify-artifact')
    assert.equal(calls[0]!.init.method, 'POST')
    assert.equal((calls[0]!.init.headers as Record<string, string>).Authorization, 'Bearer secret-token-abc')
    assert.deepEqual(JSON.parse(String(calls[0]!.init.body)), {
      path: 'F:\\Videos\\clip.mkv',
      frame_index: 120,
      x_norm: 0.25,
      y_norm: 0.35,
    })
    assert.deepEqual(result, MATCHED_RESULT)
  })

  it('supports CoreConnection shape and parses unmatched response cleanly', async () => {
    const connection: CoreConnection = {
      connected: true,
      port: 51923,
      sessionToken: 'core-tok-777',
      statusMessage: 'connected',
    }
    const calls: Array<{ url: string; init: RequestInit }> = []
    const fetchImpl = (async (input: string | URL | Request, init?: RequestInit) => {
      calls.push({ url: String(input), init: init ?? {} })
      return new Response(JSON.stringify(UNMATCHED_RESULT), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    }) as unknown as typeof fetch

    const result = await identifyArtifactAtPoint(connection, {
      path: 'F:\\Videos\\clip.mkv',
      frameIndex: 120,
      xNorm: 0.82,
      yNorm: 0.11,
      fetchImpl,
    })

    assert.equal(calls[0]!.url, 'http://127.0.0.1:51923/api/v1/preview/identify-artifact')
    assert.equal((calls[0]!.init.headers as Record<string, string>).Authorization, 'Bearer core-tok-777')
    assert.equal(result.matched, false)
    assert.equal(result.artifact_type, null)
    assert.equal(result.box, null)
    assert.equal(result.message, UNMATCHED_RESULT.message)
  })

  it('validates input bounds, rejects disconnected core, and redacts token on errors', async () => {
    const unusedFetch = (async () => {
      throw new Error('should not be called')
    }) as unknown as typeof fetch

    await assert.rejects(
      () => identifyArtifactAtPoint(
        { connected: false, port: null, sessionToken: null, statusMessage: 'offline' },
        { path: 'F:\\clip.mkv', frameIndex: 0, xNorm: 0.5, yNorm: 0.5, fetchImpl: unusedFetch },
      ),
      /not connected/i,
    )

    await assert.rejects(
      () => identifyArtifactAtPoint(
        { baseUrl: 'http://127.0.0.1:43127', token: 'tok-1' },
        { path: 'F:\\clip.mkv', frameIndex: 0, xNorm: 1.2, yNorm: 0.5, fetchImpl: unusedFetch },
      ),
      /xNorm/i,
    )

    const token = 'super-secret-token-999'
    const failingFetch = (async () => new Response(
      JSON.stringify({ error: { code: 'internal', message: `leaked ${token}` } }),
      { status: 500, headers: { 'Content-Type': 'application/json' } },
    )) as unknown as typeof fetch

    await assert.rejects(
      () => identifyArtifactAtPoint(
        { baseUrl: 'http://127.0.0.1:43127', token },
        { path: 'F:\\clip.mkv', frameIndex: 5, xNorm: 0.5, yNorm: 0.5, fetchImpl: failingFetch },
      ),
      (err: Error) => {
        assert.equal(err.message.includes(token), false)
        assert.match(err.message, /\[redacted\]/)
        return true
      },
    )

    assert.throws(() => parseIdentifiedArtifactPointResult({ matched: 'yes' }), /matched/)
  })
})

describe('ProStudioWorkspace playable video and click-to-pick blur helpers', () => {
  it('updates selected_artifact_types cleanly without duplicates', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/ProStudioWorkspace.tsx')

      // From null -> creates a focused selection
      assert.deepEqual(mod.selectIdentifiedArtifactType(null, 'coarse_block_mosaic'), ['coarse_block_mosaic'])
      assert.deepEqual(mod.selectIdentifiedArtifactType(undefined, 'gaussian_blur'), ['gaussian_blur'])

      // Appends new type onto existing selection
      assert.deepEqual(
        mod.selectIdentifiedArtifactType(['coarse_block_mosaic'], 'gaussian_blur'),
        ['coarse_block_mosaic', 'gaussian_blur'],
      )

      // Deduplicates when already selected
      assert.deepEqual(
        mod.selectIdentifiedArtifactType(['coarse_block_mosaic', 'gaussian_blur'], 'coarse_block_mosaic'),
        ['coarse_block_mosaic', 'gaussian_blur'],
      )

      // Trims whitespace and ignores blank strings
      assert.deepEqual(
        mod.selectIdentifiedArtifactType(['coarse_block_mosaic'], '  fine_pixel_mosaic  '),
        ['coarse_block_mosaic', 'fine_pixel_mosaic'],
      )
      assert.deepEqual(
        mod.selectIdentifiedArtifactType(['coarse_block_mosaic'], '   '),
        ['coarse_block_mosaic'],
      )
    })
  })

  it('maps click coordinates accurately across letterboxed object-fit:contain frames and formats boxes/labels', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/ProStudioWorkspace.tsx')

      // 16:9 media (1920x1080) inside 800x600 container -> rendered rect is 800x450 at top=75
      const center = mod.computeNormalizedMediaPoint(
        400,
        300,
        { left: 0, top: 0, width: 800, height: 600 },
        1920,
        1080,
      )
      assert.deepEqual(center, { xNorm: 0.5, yNorm: 0.5 })

      const topLeftOfVideo = mod.computeNormalizedMediaPoint(
        0,
        75,
        { left: 0, top: 0, width: 800, height: 600 },
        1920,
        1080,
      )
      assert.deepEqual(topLeftOfVideo, { xNorm: 0, yNorm: 0 })

      const boxPct = mod.computeBoxPercentRect([480, 270, 960, 540], 1920, 1080)
      assert.deepEqual(boxPct, { leftPct: 25, topPct: 25, widthPct: 25, heightPct: 25 })

      assert.equal(
        mod.formatIdentifiedArtifactLabel('Coarse Block Mosaic', 'coarse_block_mosaic', 0.94),
        'Coarse Block Mosaic (94%)',
      )
      assert.equal(
        mod.formatIdentifiedArtifactLabel(null, 'gaussian_blur', null),
        'gaussian_blur',
      )

      const frame120Boxes = mod.getSampleBoxesForFrame(SAMPLE_REPORT, 120)
      assert.equal(frame120Boxes.length, 1)
      assert.equal(frame120Boxes[0].artifactType, 'coarse_block_mosaic')
      assert.equal(mod.getSampleBoxesForFrame(SAMPLE_REPORT, 999).length, 0)
    })
  })

  it('renders Video player mode and Pick Blur on Screen button enabled only when Demosaic is active', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/ProStudioWorkspace.tsx')
      const source: DraftSourceItem = { id: 'src-1', kind: 'file', path: 'F:\\Videos\\demo.mkv' }
      const noop = () => undefined

      const baseProps = {
        sources: [source],
        upscaleSettings: createDefaultUpscaleSettings(),
        restorationSettings: { ...DEFAULT_RESTORATION_SETTINGS_V2 },
        subtitleWorkflow: createDefaultSubtitleWorkflowSettings(),
        outputSettings: createDefaultOutputSettings(),
        connection: { connected: false, port: null, sessionToken: null, statusMessage: 'offline' },
        canSubmit: true,
        submitBlocker: null,
        onBrowseFiles: noop,
        onBrowseFolder: noop,
        onAddPaths: noop,
        onRemoveSource: noop,
        onClearSources: noop,
        onApplyProfile: noop,
        onModeChange: noop,
        onUpscaleSettingsChange: noop,
        onRestorationSettingsChange: noop,
        onSubtitleWorkflowChange: noop,
        onOutputSettingsChange: noop,
        onBrowseOutputRoot: noop,
        onStartSingle: noop,
        onSubmitBatch: noop,
      }

      const demosaicHtml = renderToStaticMarkup(createElement(mod.ProStudioWorkspace, {
        ...baseProps,
        mode: 'restore_only',
      }))
      assert.match(demosaicHtml, />Video</)
      assert.match(demosaicHtml, /Pick Blur on Screen/)
      assert.match(demosaicHtml, /<button[^>]*aria-pressed="false"[^>]*>(?:(?!<\/button>).)*Pick Blur on Screen/)
      assert.doesNotMatch(demosaicHtml, /<button[^>]*disabled=""[^>]*>(?:(?!<\/button>).)*Pick Blur on Screen/)
      assert.equal(demosaicHtml.match(/role="switch"/g)?.length, 4)

      const upscaleOnlyHtml = renderToStaticMarkup(createElement(mod.ProStudioWorkspace, {
        ...baseProps,
        mode: 'upscale_only',
      }))
      assert.match(upscaleOnlyHtml, /<button[^>]*disabled=""[^>]*>(?:(?!<\/button>).)*Pick Blur on Screen/)
    })
  })
})
