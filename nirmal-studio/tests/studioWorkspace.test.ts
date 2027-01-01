import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, it } from 'node:test'
import { createServer } from 'vite'
import {
  createDefaultUpscaleSettings,
  type BatchSummaryView,
  type UpscaleMode,
} from '../src/components/upscale/types.ts'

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

describe('Studio workspace tabs and preserved controls', () => {
  it('maps the explicit first-launch completion action to the Models tab', async () => {
    const appSource = readFileSync(new URL('../src/App.tsx', import.meta.url), 'utf8')
    const runtimeSource = readFileSync(new URL('../src/components/RuntimeSetupCard.tsx', import.meta.url), 'utf8')

    assert.match(appSource, /onChooseModels=\{\(\) => setActiveTab\('adapters'\)\}/)
    assert.match(runtimeSource, /phase === 'complete'[\s\S]*?Choose Models &amp; Downloads/)
  })

  it('defines accessible workspace tabs with keyboard navigation wrap-around', async () => {
    await withStudioServer(async (server) => {
      const appMod = await server.ssrLoadModule('/src/App.tsx')
      const { STUDIO_TABS, resolveNextTabId } = appMod
      const App = appMod.default

      const tabIds = STUDIO_TABS.map((tab: { id: string }) => tab.id)
      assert.deepEqual(tabIds, ['overview', 'scan', 'workflow', 'queue', 'adapters', 'system'])

      assert.equal(resolveNextTabId('overview', 'ArrowRight'), 'scan')
      assert.equal(resolveNextTabId('system', 'ArrowRight'), 'overview')
      assert.equal(resolveNextTabId('overview', 'ArrowLeft'), 'system')
      assert.equal(resolveNextTabId('workflow', 'ArrowLeft'), 'scan')
      assert.equal(resolveNextTabId('queue', 'Home'), 'overview')
      assert.equal(resolveNextTabId('overview', 'End'), 'system')
      assert.equal(resolveNextTabId('overview', 'Enter'), null)

      const overviewHtml = renderToStaticMarkup(createElement(App))
      assert.match(overviewHtml, /role="tablist"[^>]*aria-label="Studio workspace sections"/)
      for (const id of tabIds) {
        assert.match(overviewHtml, new RegExp(`role="tab"[^>]*id="studio-tab-${id}"[^>]*aria-controls="studio-panel-${id}"`))
        assert.match(overviewHtml, new RegExp(`id="studio-panel-${id}"[^>]*role="tabpanel"[^>]*aria-labelledby="studio-tab-${id}"`))
      }
      assert.match(overviewHtml, /id="studio-tab-overview"[^>]*aria-selected="true"[^>]*tabindex="0"/)
      assert.match(overviewHtml, /id="studio-tab-scan"[^>]*aria-selected="false"[^>]*tabindex="-1"/)
      assert.match(overviewHtml, /id="studio-panel-overview"[^>]*tabindex="0"/)
      assert.match(overviewHtml, /id="studio-panel-scan"[^>]*hidden=""/)
      assert.match(overviewHtml, /Processing overview/)
      assert.match(overviewHtml, /Quick workspace jumps/)
    })
  })

  it('preserves honest disabled states across scan, workflow, queue, and system tabs', async () => {
    await withStudioServer(async (server) => {
      const appMod = await server.ssrLoadModule('/src/App.tsx')
      const App = appMod.default

      const scanHtml = renderToStaticMarkup(createElement(App, { initialTab: 'scan' }))
      assert.match(scanHtml, /id="studio-tab-scan"[^>]*aria-selected="true"/)
      assert.match(scanHtml, /Start a video scan/)
      assert.match(scanHtml, /Core unavailable/)
      assert.match(scanHtml, /Source video path/)
      assert.match(scanHtml, /Output file path \(later stage\)/)
      assert.match(scanHtml, /Verified detector weights folder/)
      assert.match(scanHtml, /<button[^>]*class="scan-start-button"[^>]*disabled=""[^>]*>Start real scan<\/button>/)

      const workflowHtml = renderToStaticMarkup(createElement(App, { initialTab: 'workflow' }))
      assert.match(workflowHtml, /id="studio-tab-workflow"[^>]*aria-selected="true"/)
      assert.match(workflowHtml, /Upscale workflow/)
      assert.match(workflowHtml, /Settings and source intake are local drafts\. Media probing is still unavailable\./)

      const queueHtml = renderToStaticMarkup(createElement(App, { initialTab: 'queue' }))
      assert.match(queueHtml, /id="studio-tab-queue"[^>]*aria-selected="true"/)
      assert.match(queueHtml, /<strong>Drafts:<\/strong> 0/)
      assert.match(queueHtml, /<strong>Batches:<\/strong> 0/)

      const systemHtml = renderToStaticMarkup(createElement(App, { initialTab: 'system' }))
      assert.match(systemHtml, /id="studio-tab-system"[^>]*aria-selected="true"/)
      assert.match(systemHtml, /Runtime connection/)
      assert.match(systemHtml, /Core runtime/)
      assert.match(systemHtml, /Core process/)
      assert.match(systemHtml, /Full processing workers/)
      assert.match(systemHtml, /Later pipeline stages unavailable/)
    })
  })

  it('preserves all nine workflow mode options with honest unavailable labels in PresetModePanel', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/upscale/PresetModePanel.tsx')
      const { PresetModePanel } = mod
      const expectedModes: UpscaleMode[] = [
        'upscale_only',
        'restore_only',
        'restore_then_upscale',
        'subtitle_only',
        'restore_only_and_subtitle',
        'upscale_only_and_subtitle',
        'restore_then_upscale_and_subtitle',
        'convert_only',
        'convert_and_subtitle',
      ]

      const html = renderToStaticMarkup(createElement(PresetModePanel, {
        mode: 'upscale_only',
        settings: createDefaultUpscaleSettings(),
        models: null,
        onModeChange: () => {},
        onSettingsChange: () => {},
      }))
      const selectMatch = html.match(/<select[^>]*id="nirmal-upscale-mode"[^>]*>([\s\S]*?)<\/select>/)
      assert.ok(selectMatch, 'expected processing mode select')
      const optionValues = [...selectMatch[1]!.matchAll(/<option[^>]*value="([^"]*)"/g)].map((m) => m[1])
      assert.deepEqual(optionValues, expectedModes)
      assert.match(selectMatch[1]!, /value="restore_then_upscale"[^>]*>Restore \+ upscale \(unavailable\)/)
      assert.match(selectMatch[1]!, /value="restore_then_upscale_and_subtitle"[^>]*>Restore \+ upscale \+ subtitles \(unavailable\)/)
      assert.match(selectMatch[1]!, /value="restore_only"[^>]*>Standalone demosaic \(restore only\)/)
      assert.match(html, /No model descriptors are available\./)
    })
  })
})

describe('PipelineVisualizer3D telemetry honesty and camera controls', () => {
  it('clamps interactive camera state and computes bounded stage presets', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/PipelineVisualizer3D.tsx')
      const {
        DEFAULT_PIPELINE_CAMERA,
        cameraPresetForStage,
        clampCameraState,
        stepCameraState,
      } = mod

      assert.deepEqual(clampCameraState({ yaw: 999, pitch: -999, zoom: 5 }), { yaw: 68, pitch: -12, zoom: 1.6 })
      assert.deepEqual(clampCameraState({ yaw: -999, pitch: 999, zoom: 0.1 }), { yaw: -68, pitch: 48, zoom: 0.72 })
      assert.deepEqual(stepCameraState(DEFAULT_PIPELINE_CAMERA, { yaw: 10, zoom: 0.1 }), {
        yaw: -12,
        pitch: 18,
        zoom: 1.1,
      })
      const scanPreset = cameraPresetForStage('scan')
      const outputPreset = cameraPresetForStage('output_verify')
      assert.ok(scanPreset.yaw > outputPreset.yaw)
    })
  })

  it('derives pipeline stages strictly from actual telemetry and workflow gating without fake data', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/PipelineVisualizer3D.tsx')
      const { PipelineVisualizer3D, derivePipelineStages } = mod

      // 1. Idle disconnected upscale_only: scan/restore/verify skipped, later stages unavailable, no metrics.
      const idleStages = derivePipelineStages({
        mode: 'upscale_only',
        telemetry: null,
        jobStatus: 'queued',
        batches: [],
        coreConnected: false,
        processingWorkersReady: false,
      })
      assert.deepEqual(
        idleStages.map((s: { key: string; status: string }) => [s.key, s.status]),
        [
          ['scan', 'skipped'],
          ['restore', 'skipped'],
          ['verify', 'skipped'],
          ['upscale', 'unavailable'],
          ['assemble', 'unavailable'],
          ['output_verify', 'unavailable'],
        ],
      )
      for (const stage of idleStages) {
        assert.equal(stage.processed, null)
        assert.equal(stage.total, null)
        assert.equal(stage.progressRatio, null)
        assert.equal(stage.throughputText, null)
        assert.equal(stage.etaSeconds, null)
        assert.equal(stage.vramBytes, null)
      }

      const idleHtml = renderToStaticMarkup(createElement(PipelineVisualizer3D, {
        mode: 'upscale_only',
        telemetry: null,
        jobStatus: 'queued',
        batches: [],
        coreConnected: false,
        processingWorkersReady: false,
      }))
      assert.match(idleHtml, /Draft state · idle/)
      assert.match(idleHtml, /CSS 3D deck/)
      assert.match(idleHtml, /role="group"[^>]*aria-label="3D camera controls"/)
      assert.match(idleHtml, /aria-label="Orbit left"/)
      assert.match(idleHtml, /aria-label="Orbit right"/)
      assert.match(idleHtml, /aria-label="Zoom in"/)
      assert.match(idleHtml, /aria-label="Zoom out"/)
      assert.match(idleHtml, /aria-label="Reset view"/)
      assert.match(idleHtml, /data-has-live-telemetry="false"/)
      assert.doesNotMatch(idleHtml, /samples\/s|frames\/s|GiB|MiB/)

      // 2. Live Stage 1 scan telemetry populates only scan metrics and never fabricates downstream stages.
      const liveTelemetry = {
        jobId: 'job-1',
        status: 'running' as const,
        stage: 'scan' as const,
        phase: 'Coarse scan',
        progressScope: 'phase' as const,
        processed: 12,
        total: 36,
        progressPercent: 33.3,
        unit: 'samples' as const,
        throughput: { value: 4.5, unit: 'samples/s' as const },
        elapsedSeconds: 3,
        etaSeconds: 5,
        cleanFrames: 8,
        positiveFrames: 2,
        replacedFrames: null,
        lastProcessedFrame: 24,
      }
      const liveStages = derivePipelineStages({
        mode: 'restore_only',
        telemetry: liveTelemetry,
        jobStatus: 'running',
        batches: [],
        coreConnected: true,
        processingWorkersReady: false,
      })
      const scanStage = liveStages[0]!
      assert.equal(scanStage.status, 'active')
      assert.equal(scanStage.source, 'v1-live')
      assert.equal(scanStage.processed, 12)
      assert.equal(scanStage.total, 36)
      assert.equal(scanStage.throughputText, '4.5 samples/s')
      assert.equal(scanStage.etaSeconds, 5)
      assert.equal(liveStages[1]!.status, 'unavailable')
      assert.equal(liveStages[1]!.progressRatio, null)

      const liveHtml = renderToStaticMarkup(createElement(PipelineVisualizer3D, {
        mode: 'restore_only',
        telemetry: liveTelemetry,
        jobStatus: 'running',
        batches: [],
        coreConnected: true,
        processingWorkersReady: false,
        initialSelectedStage: 'scan',
      }))
      assert.match(liveHtml, /Live telemetry bound/)
      assert.match(liveHtml, /12 \/ 36 samples \(33%\)/)
      assert.match(liveHtml, /4\.5 samples\/s/)
      assert.match(liveHtml, /3s \/ 5s/)
      assert.match(liveHtml, /8 \/ 2/)

      // 3. Stage 1 complete clears throughput and ETA and marks later stages unavailable.
      const completeStages = derivePipelineStages({
        mode: 'restore_only',
        telemetry: { ...liveTelemetry, status: 'stage-complete', throughput: { value: 9, unit: 'samples/s' }, etaSeconds: 0 },
        jobStatus: 'stage-complete',
        batches: [],
        coreConnected: true,
        processingWorkersReady: true,
      })
      assert.equal(completeStages[0]!.status, 'completed')
      assert.equal(completeStages[0]!.throughputText, null)
      assert.equal(completeStages[0]!.etaSeconds, null)
      assert.equal(completeStages[1]!.status, 'unavailable')

      // 4. API v2 batch snapshot surfaces real stage runs and VRAM while hiding stalled throughput/ETA.
      const v2Batch: BatchSummaryView = {
        batch_id: 'batch-1',
        state: 'running',
        accepted_count: 1,
        rejected_count: 0,
        items: [{
          input: 'F:\\Videos\\clip.mkv',
          job_id: 'job-v2-1',
          state: 'upscaling',
          error: null,
          stage: 'upscale',
          stages: [
            { stage: 'scan', attempt: 1, state: 'skipped' },
            { stage: 'restore', attempt: 1, state: 'skipped' },
            { stage: 'verify', attempt: 1, state: 'skipped' },
            { stage: 'upscale', attempt: 1, state: 'running' },
            { stage: 'assemble', attempt: 1, state: 'queued' },
            { stage: 'output_verify', attempt: 1, state: 'queued' },
          ],
          progress: {
            completed_windows: 2,
            total_windows: 4,
            effective_device: 'cuda:0',
            model_id: 'realesrgan-x2',
          },
          profile: {
            model_id: 'realesrgan-x2',
            vram_bytes: 3 * 1024 * 1024 * 1024,
            ram_bytes: null,
            elapsed_seconds: 18,
            selected_device: 'cuda:0',
            device_rationale: null,
          },
          observed_throughput: { value: 1.5, unit: 'windows/s', sampleCount: 3, spanSeconds: 6 },
          observed_eta: { seconds: 10, sampleCount: 3, spanSeconds: 6, basis: 'windows' },
          telemetry_stalled: true,
        }],
      }
      const v2Stages = derivePipelineStages({
        mode: 'upscale_only',
        telemetry: { ...liveTelemetry, status: 'stage-complete', throughput: null, etaSeconds: null },
        jobStatus: 'stage-complete',
        batches: [v2Batch],
        coreConnected: true,
        processingWorkersReady: true,
      })
      const upscaleStage = v2Stages.find((s: { key: string }) => s.key === 'upscale')!
      assert.equal(upscaleStage.status, 'active')
      assert.equal(upscaleStage.source, 'v2-snapshot')
      assert.equal(upscaleStage.progressRatio, 0.5)
      assert.equal(upscaleStage.vramBytes, 3 * 1024 * 1024 * 1024)
      assert.equal(upscaleStage.throughputText, null)
      assert.equal(upscaleStage.etaSeconds, null)

      const v2Html = renderToStaticMarkup(createElement(PipelineVisualizer3D, {
        mode: 'upscale_only',
        telemetry: null,
        jobStatus: 'queued',
        batches: [v2Batch],
        coreConnected: true,
        processingWorkersReady: true,
        initialSelectedStage: 'upscale',
      }))
      assert.match(v2Html, /2 \/ 4 windows \(50%\)/)
      assert.match(v2Html, /3\.00 GiB · cuda:0/)
      assert.match(v2Html, /API v2 snapshot/)

      // 5. Subtitle-only mode skips all video stages and reports draft policy truthfully.
      const subStages = derivePipelineStages({
        mode: 'subtitle_only',
        telemetry: null,
        jobStatus: 'queued',
        batches: [],
        coreConnected: true,
        processingWorkersReady: true,
      })
      assert.ok(subStages.every((s: { status: string }) => s.status === 'skipped'))
      const subHtml = renderToStaticMarkup(createElement(PipelineVisualizer3D, {
        mode: 'subtitle_only',
        telemetry: null,
        jobStatus: 'queued',
        batches: [],
        coreConnected: true,
        processingWorkersReady: true,
      }))
      assert.match(subHtml, /does not emit separate subtitle stage telemetry/i)
    })
  })
})
