import assert from 'node:assert/strict'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, it } from 'node:test'
import { createServer } from 'vite'

const JOB_ID = '33333333-3333-4333-8333-333333333333'
const AT = '2026-12-29T12:00:00.000Z'

function makeFakeWebSocketClass() {
  type Listener = (event: { data?: string; code?: number }) => void
  class FakeWebSocket {
    static instances: FakeWebSocket[] = []
    url: string
    sent: string[] = []
    closed = false
    private listeners = new Map<string, Listener[]>()
    constructor(url: string) {
      this.url = url
      FakeWebSocket.instances.push(this)
    }
    addEventListener(type: string, listener: Listener) {
      const list = this.listeners.get(type) ?? []
      list.push(listener)
      this.listeners.set(type, list)
    }
    send(data: string) {
      this.sent.push(data)
    }
    close(code = 1000) {
      this.closed = true
      this.emit('close', { code })
    }
    emit(type: string, event: { data?: string; code?: number } = {}) {
      for (const listener of this.listeners.get(type) ?? []) listener(event)
    }
    emitJson(frame: unknown) {
      this.emit('message', { data: JSON.stringify(frame) })
    }
  }
  return FakeWebSocket
}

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

describe('ProcessingTelemetry honest Stage 1 and backend event contracts', () => {
  it('clears throughput and never displays ETA 0s on scan completion or active zero ETA', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/ProcessingTelemetry.tsx')
      const {
        ProcessingTelemetryPanel,
        STAGE_1_COMPLETE_LABEL,
        createStageCompleteTelemetry,
        telemetryFromProgressEvent,
      } = mod

      const complete = telemetryFromProgressEvent({
        protocol_version: 1,
        job_id: JOB_ID,
        seq: 5,
        at: AT,
        type: 'scan.progress',
        data: {
          phase: 'complete',
          progress_scope: 'stage',
          processed_samples: 36,
          total_samples: 36,
          progress_percent: 100,
          elapsed_seconds: 14.2,
          samples_per_second: 8.5,
          phase_eta_seconds: 0,
          last_processed_frame: 35,
          decoded_frame: 35,
          total_frames: 36,
          detector_fps: 9.2,
          positive_count: 2,
          skipped_frame_count: 10,
        },
      })
      assert.equal(complete.status, 'stage-complete')
      assert.equal(complete.phase, STAGE_1_COMPLETE_LABEL)
      assert.equal(complete.throughput, null)
      assert.equal(complete.etaSeconds, null)
      assert.equal(complete.cleanFrames, 10)
      assert.equal(complete.positiveFrames, 2)

      const completeHtml = renderToStaticMarkup(createElement(ProcessingTelemetryPanel, { telemetry: complete }))
      assert.match(completeHtml, /Stage 1 complete/)
      assert.doesNotMatch(completeHtml, /Current stage finished/)
      assert.doesNotMatch(completeHtml, /<strong[^>]*>0s<\/strong>/)
      assert.match(completeHtml, /Unavailable while later stages are gated/)

      // Defensive UI rendering even if a caller passes stale throughput/ETA with stage-complete status.
      const poisonedHtml = renderToStaticMarkup(createElement(ProcessingTelemetryPanel, {
        telemetry: {
          ...complete,
          throughput: { value: 12.3, unit: 'samples/s' },
          etaSeconds: 0,
        },
      }))
      assert.doesNotMatch(poisonedHtml, /12\.3 samples\/s/)
      assert.doesNotMatch(poisonedHtml, /<strong[^>]*>0s<\/strong>/)
      assert.match(poisonedHtml, /Unavailable while later stages are gated/)

      // Active scan phase with sub-second positive ETA displays <1s rather than 0s; ETA 0 becomes unavailable.
      const zeroEtaRunning = telemetryFromProgressEvent({
        protocol_version: 1,
        job_id: JOB_ID,
        seq: 3,
        at: AT,
        type: 'scan.progress',
        data: {
          phase: 'coarse',
          progress_scope: 'phase',
          processed_samples: 36,
          total_samples: 36,
          progress_percent: 100,
          elapsed_seconds: 4,
          samples_per_second: 9,
          phase_eta_seconds: 0,
          last_processed_frame: 35,
        },
      })
      assert.equal(zeroEtaRunning.etaSeconds, null)

      const subSecondHtml = renderToStaticMarkup(createElement(ProcessingTelemetryPanel, {
        telemetry: { ...zeroEtaRunning, etaSeconds: 0.4 },
      }))
      assert.match(subSecondHtml, /&lt;1s/)
      assert.doesNotMatch(subSecondHtml, /Phase ETA[\s\S]*?<strong[^>]*>0s<\/strong>/)

      // createStageCompleteTelemetry clears stale in-progress processed/total/progressPercent/throughput/ETA.
      const cleared = createStageCompleteTelemetry(JOB_ID, {
        ...zeroEtaRunning,
        processed: 12,
        total: 36,
        progressPercent: 33.3,
        throughput: { value: 9, unit: 'samples/s' },
        etaSeconds: 2.7,
        cleanFrames: 5,
        positiveFrames: 2,
        lastProcessedFrame: 24,
      })
      assert.equal(cleared.status, 'stage-complete')
      assert.equal(cleared.processed, null)
      assert.equal(cleared.total, null)
      assert.equal(cleared.progressPercent, null)
      assert.equal(cleared.throughput, null)
      assert.equal(cleared.etaSeconds, null)
      assert.equal(cleared.elapsedSeconds, 4)
      assert.equal(cleared.cleanFrames, 5)
      assert.equal(cleared.positiveFrames, 2)
      assert.equal(cleared.lastProcessedFrame, 24)
    })
  })

  it('maps real backend restore.progress and assembly.progress without fabricating fields or detector-positive counts', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/ProcessingTelemetry.tsx')
      const { ProcessingTelemetryPanel, telemetryFromProgressEvent } = mod

      const restoreWin = telemetryFromProgressEvent({
        protocol_version: 1,
        job_id: JOB_ID,
        seq: 10,
        at: AT,
        type: 'restore.progress',
        data: {
          phase: 'window_completed',
          span_id: 'span-1',
          window_index: 0,
          window_count: 3,
          last_completed_frame: 95,
        },
      })
      assert.equal(restoreWin.stage, 'restore')
      assert.equal(restoreWin.status, 'running')
      assert.equal(restoreWin.processed, 1)
      assert.equal(restoreWin.total, 3)
      assert.equal(restoreWin.unit, 'windows')
      assert.equal(restoreWin.throughput, null)
      assert.equal(restoreWin.elapsedSeconds, null)
      assert.equal(restoreWin.etaSeconds, null)
      assert.equal(restoreWin.cleanFrames, null)
      assert.equal(restoreWin.positiveFrames, null)
      assert.equal(restoreWin.lastProcessedFrame, 95)

      const restoreSkipped = telemetryFromProgressEvent({
        protocol_version: 1,
        job_id: JOB_ID,
        seq: 11,
        at: AT,
        type: 'restore.progress',
        data: {
          phase: 'span_skipped',
          span_id: 'span-2',
          window_index: 0,
          window_count: 0,
          last_completed_frame: -1,
          status: 'skipped_clean',
        },
      })
      assert.equal(restoreSkipped.processed, null)
      assert.equal(restoreSkipped.total, null)
      assert.equal(restoreSkipped.lastProcessedFrame, null)
      assert.match(restoreSkipped.phase, /skipped clean/i)

      const restoreFailed = telemetryFromProgressEvent({
        protocol_version: 1,
        job_id: JOB_ID,
        seq: 12,
        at: AT,
        type: 'restore.progress',
        data: {
          phase: 'span_failed',
          span_id: 'span-3',
          window_index: 0,
          window_count: 0,
          last_completed_frame: -1,
          status: 'unavailable',
        },
      })
      assert.equal(restoreFailed.status, 'failed')

      const assembly = telemetryFromProgressEvent({
        protocol_version: 1,
        job_id: JOB_ID,
        seq: 20,
        at: AT,
        type: 'assembly.progress',
        data: {
          total_video_frames: 600,
          replaced_frame_count: 42,
        },
      })
      assert.equal(assembly.stage, 'assemble')
      assert.equal(assembly.processed, 600)
      assert.equal(assembly.total, null)
      assert.equal(assembly.throughput, null)
      assert.equal(assembly.elapsedSeconds, null)
      assert.equal(assembly.etaSeconds, null)
      assert.equal(assembly.cleanFrames, null)
      assert.equal(assembly.positiveFrames, null)
      assert.equal(assembly.replacedFrames, 42)

      const assemblyHtml = renderToStaticMarkup(createElement(ProcessingTelemetryPanel, { telemetry: assembly }))
      assert.match(assemblyHtml, /Replaced frames/)
      assert.match(assemblyHtml, /Frames replaced during assembly/)
      assert.doesNotMatch(assemblyHtml, /Detector-positive frames/)
    })
  })

  it('clears Stage 1 progress/throughput/ETA in coreClient when stage.changed completed or snapshot arrives', async () => {
    const FakeWebSocket = makeFakeWebSocketClass()
    const previousWebSocket = globalThis.WebSocket
    globalThis.WebSocket = FakeWebSocket as unknown as typeof WebSocket
    try {
      await withStudioServer(async (server) => {
        const mod = await server.ssrLoadModule('/src/lib/coreClient.ts')
        const { subscribeToScanJob } = mod
        const telemetryUpdates: Array<Record<string, unknown>> = []
        const statusUpdates: Array<{ status: string; message: string }> = []

        const sub = subscribeToScanJob(
          { connected: true, port: 49152, sessionToken: 'test-token', statusMessage: 'ok' },
          JOB_ID,
          0,
          (telemetry: Record<string, unknown>) => telemetryUpdates.push(telemetry),
          (status: string, message: string) => statusUpdates.push({ status, message }),
        )
        const socket = FakeWebSocket.instances[0]!
        socket.emit('open')
        socket.emitJson({ type: 'auth.ok', session_id: 's1' })
        socket.emitJson({
          protocol_version: 1,
          job_id: JOB_ID,
          seq: 1,
          at: AT,
          type: 'scan.progress',
          data: {
            phase: 'coarse',
            progress_scope: 'phase',
            processed_samples: 10,
            total_samples: 100,
            progress_percent: 10,
            elapsed_seconds: 5,
            samples_per_second: 2,
            phase_eta_seconds: 45,
            last_processed_frame: 20,
            positive_count: 1,
            skipped_frame_count: 4,
          },
        })
        socket.emitJson({
          protocol_version: 1,
          job_id: JOB_ID,
          seq: 2,
          at: AT,
          type: 'stage.changed',
          data: { stage: 'scan', state: 'completed' },
        })

        const afterStageComplete = telemetryUpdates[telemetryUpdates.length - 1]!
        assert.equal(afterStageComplete.status, 'stage-complete')
        assert.equal(afterStageComplete.processed, null)
        assert.equal(afterStageComplete.total, null)
        assert.equal(afterStageComplete.progressPercent, null)
        assert.equal(afterStageComplete.throughput, null)
        assert.equal(afterStageComplete.etaSeconds, null)
        assert.equal(afterStageComplete.positiveFrames, 1)
        assert.equal(afterStageComplete.cleanFrames, 4)

        // Snapshot reporting completed scan stage with stale coarse progress also clears progress/throughput/ETA.
        socket.emitJson({
          protocol_version: 1,
          job_id: JOB_ID,
          seq: 3,
          at: AT,
          type: 'job.snapshot',
          data: {
            state: 'scanning',
            stage: 'scan',
            stage_runs: [{ stage: 'scan', state: 'completed' }],
            progress: {
              stage: 'scan',
              phase: 'coarse',
              processed_samples: 50,
              total_samples: 100,
              progress_percent: 50,
              elapsed_seconds: 12,
              samples_per_second: 4,
              phase_eta_seconds: 12.5,
              last_processed_frame: 99,
              positive_count: 3,
              skipped_frame_count: 15,
            },
          },
        })
        const afterSnapshot = telemetryUpdates[telemetryUpdates.length - 1]!
        assert.equal(afterSnapshot.status, 'stage-complete')
        assert.equal(afterSnapshot.processed, null)
        assert.equal(afterSnapshot.total, null)
        assert.equal(afterSnapshot.progressPercent, null)
        assert.equal(afterSnapshot.throughput, null)
        assert.equal(afterSnapshot.etaSeconds, null)
        assert.equal(afterSnapshot.elapsedSeconds, 12)
        assert.equal(afterSnapshot.positiveFrames, 3)
        assert.equal(afterSnapshot.cleanFrames, 15)
        assert.equal(statusUpdates[statusUpdates.length - 1]?.status, 'stage-complete')

        sub.close()
      })
    } finally {
      globalThis.WebSocket = previousWebSocket
    }
  })
})
