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

const JOB_ID = 'b5f58938-46b5-4d30-b938-20a6d8145ee0'
const SPAN_ID = '08968e9d-981a-4b63-9c93-e9e8c68383bc'
const TOKEN = 'sensitive-test-token-123'
const connection = {
  connected: true,
  port: 39121,
  sessionToken: TOKEN,
  statusMessage: 'Connected',
}

function wireManifest(overrides: Record<string, unknown> = {}) {
  return {
    manifest_version: 1,
    job_id: JOB_ID,
    source: null,
    revision: 7,
    spans: [
      {
        span_id: SPAN_ID,
        revision: 7,
        start_frame: 20,
        end_frame: 39,
        kind: 'mosaic_ltx',
        state: 'detected',
        shot_id: 2,
        confidence: 0.876,
        rois: [],
        context_start_frame: null,
        context_end_frame: null,
        retry_count: 0,
        manual_rois: [],
        metrics: {},
        output_ref: null,
        stage2_result: null,
      },
    ],
    ...overrides,
  }
}

function manifestForTrack() {
  return {
    jobId: JOB_ID,
    revision: 7,
    spans: [
      {
        spanId: SPAN_ID,
        revision: 7,
        startFrame: 20,
        endFrame: 39,
        kind: 'mosaic_ltx' as const,
        state: 'detected' as const,
        shotId: 2,
        confidence: 0.876,
        manualRois: [],
        enabled: true,
      },
      {
        spanId: '4c6fa9e4-8477-42bf-9c93-8a420caf4a38',
        revision: 7,
        startFrame: 50,
        endFrame: 59,
        kind: 'prior_demosaic_rescue' as const,
        state: 'disabled' as const,
        shotId: 3,
        confidence: 0.61,
        manualRois: [],
        enabled: false,
      },
    ],
  }
}

describe('span client', () => {
  it('fails closed while offline and rejects invalid job IDs before fetch', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/lib/spansClient.ts')
      let calls = 0
      const fetchImpl = async () => {
        calls += 1
        return new Response(JSON.stringify(wireManifest()), { status: 200 })
      }

      await assert.rejects(
        mod.fetchJobSpans({ ...connection, connected: false }, JOB_ID, { fetchImpl }),
        (error: Error & { code?: string }) => error.code === 'unavailable',
      )
      await assert.rejects(
        mod.fetchJobSpans(connection, 'not-a-uuid', { fetchImpl }),
        (error: Error & { code?: string }) => error.code === 'invalid_request',
      )
      assert.equal(calls, 0)
    })
  })

  it('sends a Bearer header without putting the token in the URL and parses a valid manifest', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/lib/spansClient.ts')
      let receivedUrl = ''
      let receivedHeaders: HeadersInit | undefined
      const result = await mod.fetchJobSpans(connection, JOB_ID, {
        fetchImpl: async (input: RequestInfo | URL, init?: RequestInit) => {
          receivedUrl = String(input)
          receivedHeaders = init?.headers
          return new Response(JSON.stringify(wireManifest()), { status: 200 })
        },
      })

      assert.equal(receivedUrl, `http://127.0.0.1:${connection.port}/api/v1/jobs/${JOB_ID}/spans`)
      assert.equal(new Headers(receivedHeaders).get('Authorization'), `Bearer ${TOKEN}`)
      assert.ok(!receivedUrl.includes(TOKEN))
      assert.equal(result.jobId, JOB_ID)
      assert.equal(result.revision, 7)
      assert.equal(result.spans[0].startFrame, 20)
      assert.equal(result.spans[0].enabled, true)
    })
  })

  it('redacts server-provided token text from HTTP errors', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/lib/spansClient.ts')
      await assert.rejects(
        mod.fetchJobSpans(connection, JOB_ID, {
          fetchImpl: async () => new Response(JSON.stringify({ error: { message: TOKEN } }), { status: 401 }),
        }),
        (error: Error & { code?: string }) => {
          assert.equal(error.code, 'http')
          assert.ok(!error.message.includes(TOKEN))
          return true
        },
      )
    })
  })

  it('patches using snake_case SpanPatch fields, identifies 409 conflicts, and parses updates', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/lib/spansClient.ts')
      let requestUrl = ''
      let requestInit: RequestInit | undefined
      const updated = await mod.patchJobSpan(connection, JOB_ID, SPAN_ID, {
        expectedRevision: 7,
        enabled: false,
      }, {
        fetchImpl: async (input: RequestInfo | URL, init?: RequestInit) => {
          requestUrl = String(input)
          requestInit = init
          return new Response(JSON.stringify(wireManifest({
            revision: 8,
            spans: wireManifest().spans.map((span) => ({ ...span, revision: 8, state: 'disabled' })),
          })), { status: 200 })
        },
      })

      assert.equal(requestUrl, `http://127.0.0.1:${connection.port}/api/v1/jobs/${JOB_ID}/spans/${SPAN_ID}`)
      assert.equal(requestInit?.method, 'PATCH')
      assert.deepEqual(JSON.parse(String(requestInit?.body)), { expected_revision: 7, enabled: false })
      assert.equal(updated.revision, 8)
      assert.equal(updated.spans[0].enabled, false)

      await assert.rejects(
        mod.patchJobSpan(connection, JOB_ID, SPAN_ID, { expectedRevision: 7, enabled: false }, {
          fetchImpl: async () => new Response(JSON.stringify({ error: { code: 'revision_conflict' } }), { status: 409 }),
        }),
        (error: Error & { code?: string; status?: number }) => error.code === 'conflict' && error.status === 409,
      )
    })
  })
})

describe('MosaicSpanTrack', () => {
  it('shows an honest empty state with no job and no synthetic markers', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/MosaicSpanTrack.tsx')
      const html = renderToStaticMarkup(createElement(mod.MosaicSpanTrack, {
        connection: { ...connection, connected: false },
        jobId: null,
        totalFrames: 100,
        currentFrame: 0,
      }))

      assert.match(html, /No detected mosaic spans yet — run a Scan job to inspect spans/)
      assert.ok(!html.includes('class="nrm-span-marker"'))
    })
  })

  it('renders proportional markers, frame/confidence labels, and enabled/disabled switch state', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/MosaicSpanTrack.tsx')
      const html = renderToStaticMarkup(createElement(mod.MosaicSpanTrack, {
        connection,
        jobId: JOB_ID,
        totalFrames: 100,
        currentFrame: 20,
        initialManifest: manifestForTrack(),
      }))

      assert.match(html, /style="left:20%;width:20%"/)
      assert.match(html, /Frames 20–39/)
      assert.match(html, /Confidence 88%/)
      assert.match(html, /role="switch"[^>]*aria-checked="true"/)
      assert.match(html, /role="switch"[^>]*aria-checked="false"/)
      assert.match(html, /Prior-demosaic rescue · Skipped/)
    })
  })
})
