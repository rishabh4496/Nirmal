import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  PREVIEW_CANCEL_PATH,
  PREVIEW_FRAME_PATH,
  PREVIEW_MEDIA_TICKET_PATH,
  PREVIEW_PROBE_PATH,
  PREVIEW_TOKEN_HEADER,
  PREVIEW_UNLOAD_PATH,
  PREVIEW_WS_PATH,
  InstantFrameSessionClient,
  buildPreviewFrameBody,
  cancelPreviewRequest,
  encodeInstantFrameBinaryPacket,
  isStillImagePath,
  parseFrameResponse,
  parseInstantFrameBinaryPacket,
  parseProbeResponse,
  previewFrameTimeoutMs,
  probeMediaPreview,
  probeVideoPreview,
  redactPreviewText,
  renderPreviewFrame,
  requestPlayableMediaStream,
  unloadPreviewModels,
  type InstantFrameDelivered,
  type InstantFrameSocketLike,
  type ObjectUrlManagerLike,
} from '../src/lib/previewClient.ts'
import {
  createCompareRunsManager,
  type CompareMode,
  type CompareRunSnapshot,
} from '../src/lib/compareRuns.ts'
import type { CoreConnection } from '../src/lib/coreClient.ts'
import type { InstantFrameWsResponseHeader } from '../src/lib/telemetry_types.ts'

const TOKEN = 'secret-preview-session-token-99'
const CONNECTED: CoreConnection = {
  connected: true,
  port: 43149,
  sessionToken: TOKEN,
  statusMessage: 'connected',
}
const DISCONNECTED: CoreConnection = {
  connected: false,
  port: null,
  sessionToken: null,
  statusMessage: 'disconnected',
}

function createFakeUrlManager(): {
  manager: ObjectUrlManagerLike
  created: string[]
  revoked: string[]
  active: Set<string>
} {
  let id = 0
  const created: string[] = []
  const revoked: string[] = []
  const active = new Set<string>()
  return {
    created,
    revoked,
    active,
    manager: {
      createObjectURL(_blob: Blob): string {
        id += 1
        const url = `blob:nirmal-test/${id}`
        created.push(url)
        active.add(url)
        return url
      },
      revokeObjectURL(url: string): void {
        revoked.push(url)
        active.delete(url)
      },
    },
  }
}

class MockInstantFrameSocket implements InstantFrameSocketLike {
  static instances: MockInstantFrameSocket[] = []
  binaryType = 'blob'
  readyState = 0
  readonly url: string
  readonly sent: Array<string | ArrayBuffer | Uint8Array> = []
  readonly listeners = new Map<string, Set<(...args: unknown[]) => void>>()
  closedWith: { code?: number; reason?: string } | null = null

  constructor(url: string) {
    this.url = url
    MockInstantFrameSocket.instances.push(this)
  }

  addEventListener(type: 'open', listener: () => void): void
  addEventListener(type: 'message', listener: (event: { data: unknown }) => void): void
  addEventListener(type: 'error', listener: () => void): void
  addEventListener(type: 'close', listener: (event: { code?: number; reason?: string }) => void): void
  addEventListener(type: string, listener: (...args: unknown[]) => void): void {
    const set = this.listeners.get(type) ?? new Set()
    set.add(listener)
    this.listeners.set(type, set)
  }

  removeEventListener(type: string, listener: (...args: unknown[]) => void): void {
    this.listeners.get(type)?.delete(listener)
  }

  send(data: string | ArrayBuffer | Uint8Array): void {
    this.sent.push(data)
  }

  close(code?: number, reason?: string): void {
    this.readyState = 3
    this.closedWith = { code, reason }
  }

  emit(type: string, payload?: unknown): void {
    if (type === 'open') this.readyState = 1
    if (type === 'close') this.readyState = 3
    for (const fn of Array.from(this.listeners.get(type) ?? [])) {
      fn(payload)
    }
  }
}

function makeFrameHeader(
  overrides: Partial<InstantFrameWsResponseHeader> = {},
): InstantFrameWsResponseHeader {
  return {
    type: 'preview.frame',
    request_seq: 1,
    tier: 1,
    frame_index: 10,
    width: 320,
    height: 240,
    mime_type: 'image/webp',
    elapsed_ms: 18.2,
    gpu_rung: 'RUNG_3_PYTORCH_CUDA_FP16',
    temporal_window_used: 1,
    cancelled: false,
    ...overrides,
  }
}

describe('previewClient legacy exports and still-image helpers', () => {
  it('preserves all legacy previewClient exports and constants', () => {
    assert.equal(PREVIEW_TOKEN_HEADER, 'Authorization')
    assert.equal(PREVIEW_PROBE_PATH, '/api/v1/preview/probe')
    assert.equal(PREVIEW_FRAME_PATH, '/api/v1/preview/frame')
    assert.equal(PREVIEW_UNLOAD_PATH, '/api/v1/preview/unload')
    assert.equal(PREVIEW_MEDIA_TICKET_PATH, '/api/v1/preview/media-ticket')
    assert.equal(PREVIEW_CANCEL_PATH, '/api/v1/preview/cancel')
    assert.equal(PREVIEW_WS_PATH, '/api/v2/preview/ws')
    assert.equal(typeof probeVideoPreview, 'function')
    assert.equal(typeof renderPreviewFrame, 'function')
    assert.equal(typeof requestPlayableMediaStream, 'function')
    assert.equal(typeof cancelPreviewRequest, 'function')
    assert.equal(typeof unloadPreviewModels, 'function')
    assert.equal(typeof previewFrameTimeoutMs, 'function')
    assert.equal(typeof buildPreviewFrameBody, 'function')
    assert.equal(typeof parseProbeResponse, 'function')
    assert.equal(typeof parseFrameResponse, 'function')
    assert.equal(typeof redactPreviewText, 'function')
  })

  it('classifies still image paths across Windows and POSIX extensions', () => {
    for (const p of [
      'F:\\media\\photo.png',
      'C:\\pics\\FRAME.JPG',
      '/tmp/shot.jpeg',
      'D:\\scans\\img.WebP',
      'E:\\raw\\frame.bmp',
      'F:\\archive\\plate.tif',
      'F:\\archive\\plate.TIFF',
    ]) {
      assert.equal(isStillImagePath(p), true, `Expected ${p} to be still image`)
    }
    for (const p of ['F:\\clip.mp4', 'F:\\movie.mkv', 'F:\\noext', '', '   ']) {
      assert.equal(isStillImagePath(p), false, `Expected ${p} not to be still image`)
    }
  })

  it('probeMediaPreview infers and preserves mediaKind for still images and videos', async () => {
    const fakeFetch: typeof fetch = (async (_url, init) => {
      const body = JSON.parse(String(init?.body)) as { path: string }
      const isImg = isStillImagePath(body.path)
      return new Response(JSON.stringify({
        width: isImg ? 1920 : 1280,
        height: isImg ? 1080 : 720,
        fps: isImg ? 1 : 24,
        frame_count: isImg ? 1 : 240,
        duration_seconds: isImg ? 0 : 10,
        codec: isImg ? 'png' : 'h264',
        media_kind: isImg ? 'image' : 'video',
      }), { status: 200, headers: { 'Content-Type': 'application/json' } })
    }) as typeof fetch

    const imgResult = await probeMediaPreview(CONNECTED, 'F:\\photo.png', { fetchImpl: fakeFetch })
    assert.equal(imgResult.ok, true)
    if (imgResult.ok) {
      assert.equal(imgResult.value.mediaKind, 'image')
      assert.equal(imgResult.value.frameCount, 1)
    }

    const vidResult = await probeMediaPreview(CONNECTED, 'F:\\clip.mp4', { fetchImpl: fakeFetch })
    assert.equal(vidResult.ok, true)
    if (vidResult.ok) {
      assert.equal(vidResult.value.mediaKind, 'video')
      assert.equal(vidResult.value.frameCount, 240)
    }
  })
})

describe('parseInstantFrameBinaryPacket', () => {
  it('parses valid big-endian framed packets and preserves exact image bytes', () => {
    const header = makeFrameHeader({ tier: 2, temporal_window_used: 9, request_seq: 42 })
    const raw = new Uint8Array([0x52, 0x49, 0x46, 0x46, 0xde, 0xad, 0xbe, 0xef])
    const packet = encodeInstantFrameBinaryPacket(header, raw)

    const parsed = parseInstantFrameBinaryPacket(packet)
    assert.equal(parsed.ok, true)
    if (parsed.ok) {
      assert.deepEqual(parsed.value.header, header)
      assert.deepEqual(Array.from(parsed.value.imageBytes), Array.from(raw))
    }
  })

  it('rejects truncated, malformed, or out-of-bounds binary packets', () => {
    assert.equal(parseInstantFrameBinaryPacket(new Uint8Array([0, 1])).ok, false)

    const badLen = new Uint8Array(8)
    new DataView(badLen.buffer).setUint32(0, 999, false)
    assert.equal(parseInstantFrameBinaryPacket(badLen).ok, false)

    const zeroLen = new Uint8Array(8)
    assert.equal(parseInstantFrameBinaryPacket(zeroLen).ok, false)

    const badHeader = encodeInstantFrameBinaryPacket(
      { ...makeFrameHeader(), gpu_rung: 'INVALID_RUNG' as never },
      new Uint8Array([1, 2]),
    )
    assert.equal(parseInstantFrameBinaryPacket(badHeader).ok, false)
  })
})

describe('InstantFrameSessionClient', () => {
  it('fails closed without opening a socket when disconnected', () => {
    MockInstantFrameSocket.instances = []
    const errors: Array<{ code: string; message: string }> = []
    const client = new InstantFrameSessionClient({
      connection: DISCONNECTED,
      webSocketImpl: MockInstantFrameSocket,
      onError: (err) => errors.push(err),
    })

    const seq = client.requestFrame({
      path: 'F:\\clip.mp4',
      media_kind: 'video',
      frame_index: 0,
      render_mode: 'original',
      coverage_mode: 'auto_spans',
    })
    assert.equal(seq, 1)
    assert.equal(MockInstantFrameSocket.instances.length, 0)
    assert.equal(errors.length, 1)
    assert.equal(errors[0]?.code, 'disconnected')
    client.close()
  })

  it('authenticates without token in URL, drops stale scrub frames, delivers Tier 1->2, and revokes object URLs', async () => {
    MockInstantFrameSocket.instances = []
    const urls = createFakeUrlManager()
    const tier1Frames: InstantFrameDelivered[] = []
    const tier2Frames: InstantFrameDelivered[] = []
    const cancelled: number[] = []
    const errors: Array<{ code: string; message: string }> = []

    const client = new InstantFrameSessionClient({
      connection: CONNECTED,
      webSocketImpl: MockInstantFrameSocket,
      urlImpl: urls.manager,
      onTier1Frame: (f) => tier1Frames.push(f),
      onTier2Frame: (f) => tier2Frames.push(f),
      onCancelled: (c) => cancelled.push(c.requestSeq),
      onError: (e) => errors.push(e),
    })

    // Rapid scrub before auth completes -> seq 1 superseded by seq 2.
    const seq1 = client.requestFrame({
      path: 'F:\\clip.mp4',
      media_kind: 'video',
      frame_index: 4,
      render_mode: 'demosaic',
      coverage_mode: 'auto_spans',
      tiers: [1, 2],
    })
    const seq2 = client.requestFrame({
      path: 'F:\\clip.mp4',
      media_kind: 'video',
      frame_index: 12,
      render_mode: 'demosaic',
      coverage_mode: 'auto_spans',
      tiers: [1, 2],
      temporal_window_frames: 9,
    })
    assert.equal(seq1, 1)
    assert.equal(seq2, 2)
    assert.deepEqual(cancelled, [1])

    assert.equal(MockInstantFrameSocket.instances.length, 1)
    const ws = MockInstantFrameSocket.instances[0]!
    assert.equal(ws.url, `ws://127.0.0.1:${CONNECTED.port}${PREVIEW_WS_PATH}`)
    assert.equal(ws.url.includes(TOKEN), false)
    assert.equal(ws.binaryType, 'arraybuffer')

    ws.emit('open')
    assert.deepEqual(JSON.parse(String(ws.sent[0])), {
      type: 'auth',
      protocol_version: 2,
      token: TOKEN,
    })

    ws.emit('message', { data: JSON.stringify({ type: 'auth.ok', session_id: 'ws-sess-1' }) })
    // Only the latest queued request (seq 2) must be sent after auth.ok.
    assert.equal(ws.sent.length, 2)
    assert.equal(JSON.parse(String(ws.sent[1])).request_seq, 2)

    // Stale frame for seq 1 arrives -> MUST be ignored without creating an object URL.
    ws.emit('message', {
      data: encodeInstantFrameBinaryPacket(makeFrameHeader({ request_seq: 1, tier: 1 }), new Uint8Array([1, 2, 3])).buffer,
    })
    await Promise.resolve()
    assert.equal(tier1Frames.length, 0)
    assert.equal(urls.created.length, 0)

    // Tier 1 then Tier 2 arrive for seq 2.
    ws.emit('message', {
      data: encodeInstantFrameBinaryPacket(
        makeFrameHeader({ request_seq: 2, tier: 1, frame_index: 12, temporal_window_used: 1 }),
        new Uint8Array([10, 20, 30]),
      ).buffer,
    })
    ws.emit('message', {
      data: encodeInstantFrameBinaryPacket(
        makeFrameHeader({ request_seq: 2, tier: 2, frame_index: 12, temporal_window_used: 9 }),
        new Uint8Array([40, 50, 60]),
      ).buffer,
    })
    await Promise.resolve()
    assert.equal(tier1Frames.length, 1)
    assert.equal(tier2Frames.length, 1)
    assert.equal(tier1Frames[0]?.objectUrl, 'blob:nirmal-test/1')
    assert.equal(tier2Frames[0]?.objectUrl, 'blob:nirmal-test/2')
    assert.equal(tier2Frames[0]?.temporalWindowUsed, 9)
    assert.equal(urls.active.size, 2)

    // Next scrub (seq 3) delivers new Tier 1 -> previous Tier 1 URL is revoked immediately!
    const seq3 = client.requestFrame({
      path: 'F:\\clip.mp4',
      media_kind: 'video',
      frame_index: 18,
      render_mode: 'demosaic',
      coverage_mode: 'auto_spans',
      tiers: [1],
    })
    assert.equal(seq3, 3)
    ws.emit('message', {
      data: encodeInstantFrameBinaryPacket(
        makeFrameHeader({ request_seq: 3, tier: 1, frame_index: 18 }),
        new Uint8Array([70, 80, 90]),
      ).buffer,
    })
    await Promise.resolve()
    assert.equal(urls.revoked.includes('blob:nirmal-test/1'), true)
    assert.equal(urls.active.size, 2)

    // Error packet redacts session token before invoking onError.
    ws.emit('message', {
      data: encodeInstantFrameBinaryPacket(
        makeFrameHeader({
          type: 'preview.error',
          request_seq: 3,
          tier: 1,
          width: 0,
          height: 0,
          mime_type: 'application/octet-stream',
          error: {
            code: 'preview_failed',
            message: `Failed with token ${TOKEN}`,
            retryable: false,
            details: {},
          },
        }),
      ).buffer,
    })
    await Promise.resolve()
    assert.equal(errors.length, 1)
    assert.equal(errors[0]?.message.includes(TOKEN), false)
    assert.equal(errors[0]?.message.includes('[redacted]'), true)

    // Closing the session deterministically revokes all remaining active object URLs.
    client.close()
    assert.equal(urls.active.size, 0)
    assert.equal(urls.revoked.length, urls.created.length)
  })

  it('falls back gracefully to HTTP preview when WebSocket closes unexpectedly', async () => {
    MockInstantFrameSocket.instances = []
    const urls = createFakeUrlManager()
    const delivered: InstantFrameDelivered[] = []
    const png1x1 = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC'

    const fakeFetch: typeof fetch = (async () => new Response(JSON.stringify({
      frame_index: 7,
      original_data_url: png1x1,
      rendered_data_url: png1x1,
      render_ms: 12,
      model_used: 'kiyo-v4',
    }), { status: 200, headers: { 'Content-Type': 'application/json' } })) as typeof fetch

    const client = new InstantFrameSessionClient({
      connection: CONNECTED,
      webSocketImpl: MockInstantFrameSocket,
      fetchImpl: fakeFetch,
      urlImpl: urls.manager,
      onTier1Frame: (f) => delivered.push(f),
    })

    client.requestFrame({
      path: 'F:\\clip.mp4',
      media_kind: 'video',
      frame_index: 7,
      render_mode: 'demosaic',
      coverage_mode: 'auto_spans',
      tiers: [1],
    })
    const ws = MockInstantFrameSocket.instances[0]!
    // Unexpected non-1008 drop triggers HTTP fallback automatically.
    ws.emit('close', { code: 1006, reason: 'abnormal closure' })
    await new Promise((resolve) => setTimeout(resolve, 25))

    assert.equal(client.getState(), 'fallback_http')
    assert.equal(delivered.length, 1)
    assert.equal(delivered[0]?.transport, 'http_fallback')
    assert.equal(delivered[0]?.frameIndex, 7)

    client.close()
    assert.equal(urls.active.size, 0)
  })

  it('does not fall back to HTTP when WebSocket closes with 1008 unauthorized', async () => {
    MockInstantFrameSocket.instances = []
    let fetchCalls = 0
    const errors: Array<{ code: string }> = []
    const client = new InstantFrameSessionClient({
      connection: CONNECTED,
      webSocketImpl: MockInstantFrameSocket,
      fetchImpl: (async () => {
        fetchCalls += 1
        return new Response('{}', { status: 200 })
      }) as typeof fetch,
      onError: (e) => errors.push(e),
    })

    client.requestFrame({
      path: 'F:\\clip.mp4',
      media_kind: 'video',
      frame_index: 0,
      render_mode: 'original',
      coverage_mode: 'auto_spans',
    })
    MockInstantFrameSocket.instances[0]!.emit('close', { code: 1008, reason: 'unauthorized' })
    await new Promise((resolve) => setTimeout(resolve, 10))

    assert.equal(fetchCalls, 0)
    assert.equal(client.getState(), 'error')
    assert.equal(errors[0]?.code, 'unauthorized')
    client.close()
  })
})

describe('createCompareRunsManager (Run-vs-Run compare & snapshot lifecycle)', () => {
  function samplePin(index: number, mediaPath = 'F:\\video.mp4') {
    return {
      mediaPath,
      frameIndex: 10 + index,
      tier: (index % 2 === 0 ? 2 : 1) as 1 | 2,
      modelId: index % 2 === 0 ? 'kiyo-ltx-v1.2' : 'kiyo-v4',
      strength: 1.0 + index * 0.05,
      coverageMode: 'auto_spans' as const,
      gpuRung: 'RUNG_3_PYTORCH_CUDA_FP16' as const,
      elapsedMs: 42 + index,
      blob: new Blob([new Uint8Array([index, index + 1])], { type: 'image/webp' }),
      width: 1920,
      height: 1080,
    }
  }

  it('pins Snapshot A and Snapshot B, switches modes, and resolves compare pairs', () => {
    const urls = createFakeUrlManager()
    const modesSeen: CompareMode[] = []
    const mgr = createCompareRunsManager({ urlImpl: urls.manager, maxSnapshots: 5 })
    const unsubscribe = mgr.subscribe((state) => modesSeen.push(state.mode))

    assert.equal(mgr.getState().mode, 'source_vs_live')

    const snapA: CompareRunSnapshot = mgr.pinSnapshot(samplePin(1), 'A')
    assert.equal(mgr.getState().mode, 'snapshot_vs_live')
    assert.equal(mgr.getSlotSnapshot('A')?.runId, snapA.runId)
    assert.equal(mgr.getSlotSnapshot('B'), null)

    const pairA = mgr.resolveComparePair(
      { imageUrl: 'blob:source' },
      { imageUrl: 'blob:live' },
    )
    assert.equal(pairA.effectiveMode, 'snapshot_vs_live')
    assert.equal(pairA.leftUrl, snapA.imageUrl)
    assert.equal(pairA.rightUrl, 'blob:live')

    const snapB = mgr.pinSnapshot(samplePin(2), 'B')
    assert.equal(mgr.getState().mode, 'snapshot_a_vs_b')
    assert.equal(mgr.getSlotSnapshot('B')?.runId, snapB.runId)

    const pairAB = mgr.resolveComparePair(
      { imageUrl: 'blob:source' },
      { imageUrl: 'blob:live' },
    )
    assert.equal(pairAB.effectiveMode, 'snapshot_a_vs_b')
    assert.equal(pairAB.leftUrl, snapA.imageUrl)
    assert.equal(pairAB.rightUrl, snapB.imageUrl)

    mgr.setMode('source_vs_live')
    const pairSrc = mgr.resolveComparePair(
      { imageUrl: 'blob:source' },
      { imageUrl: 'blob:live' },
    )
    assert.equal(pairSrc.effectiveMode, 'source_vs_live')
    assert.equal(pairSrc.leftUrl, 'blob:source')
    assert.equal(pairSrc.rightUrl, 'blob:live')

    // Unpinning A promotes B into Slot A and revokes A's URL.
    assert.equal(mgr.unpinSnapshot(snapA.runId), true)
    assert.equal(urls.revoked.includes(snapA.imageUrl), true)
    assert.equal(mgr.getSlotSnapshot('A')?.runId, snapB.runId)
    assert.equal(mgr.getSlotSnapshot('B'), null)

    unsubscribe()
    mgr.dispose()
    assert.equal(urls.active.size, 0)
    assert.ok(modesSeen.includes('snapshot_vs_live'))
    assert.ok(modesSeen.includes('snapshot_a_vs_b'))
  })

  it('enforces bounded retention and revokes object URLs on eviction, clear, and media switch', () => {
    const urls = createFakeUrlManager()
    const mgr = createCompareRunsManager({ urlImpl: urls.manager, maxSnapshots: 3 })

    const s1 = mgr.pinSnapshot(samplePin(1), 'A')
    const s2 = mgr.pinSnapshot(samplePin(2), 'B')
    const s3 = mgr.pinSnapshot(samplePin(3), 'A')
    // Pinning 4th snapshot must evict s1 (unprotected oldest) while keeping active A (s3) and B (s2).
    const s4 = mgr.pinSnapshot(samplePin(4), 'A')

    const state = mgr.getState()
    assert.equal(state.snapshots.length, 3)
    assert.equal(state.snapshots.some((s) => s.runId === s1.runId), false)
    assert.equal(urls.revoked.includes(s1.imageUrl), true)
    assert.equal(mgr.getSlotSnapshot('A')?.runId, s4.runId)
    assert.equal(mgr.getSlotSnapshot('B')?.runId, s2.runId)
    assert.ok(s3.runId)
    assert.equal(urls.active.size, 3)

    // Same Windows path with different case/slashes MUST NOT clear snapshots.
    mgr.setActiveMedia('f:/VIDEO.MP4')
    assert.equal(mgr.getState().snapshots.length, 3)
    assert.equal(urls.active.size, 3)

    // Switching to a different media file MUST clear snapshots and revoke all object URLs.
    mgr.setActiveMedia('F:\\other_clip.mkv')
    assert.equal(mgr.getState().snapshots.length, 0)
    assert.equal(mgr.getState().mode, 'source_vs_live')
    assert.equal(urls.active.size, 0)
    assert.equal(urls.revoked.length, urls.created.length)

    // Pinning and calling clear() revokes cleanly as well.
    mgr.pinSnapshot(samplePin(5, 'F:\\other_clip.mkv'), 'A')
    assert.equal(urls.active.size, 1)
    mgr.clear()
    assert.equal(urls.active.size, 0)
    assert.equal(mgr.getState().snapshots.length, 0)
  })
})
