import assert from 'node:assert/strict'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { beforeEach, describe, it } from 'node:test'
import { createServer } from 'vite'

import type { MediaBinItem } from '../src/contracts/opticalStudioContract.ts'
import {
  createDefaultUpscaleSettings,
  type UpscaleMode,
} from '../src/components/upscale/types.ts'
import {
  stageActions,
  stageStore,
  timelineActions,
  timelineStore,
  workspaceActions,
} from '../src/stores/index.ts'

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

const media = (id: string, overrides: Partial<MediaBinItem> = {}): MediaBinItem => ({
  id,
  path: `F:\\Videos\\${id}.mp4`,
  name: `${id}.mp4`,
  mediaKind: 'video',
  width: 1920,
  height: 1080,
  fps: 30,
  frameCount: 300,
  durationSeconds: 10,
  codec: 'h264',
  thumbnailUrl: null,
  sizeBytes: 1_000_000,
  ...overrides,
})

describe('Studio workspace media selection', () => {
  beforeEach(() => {
    stageActions.reset()
    timelineActions.reset()
  })

  it('keeps the stage and timeline bound to the same source', () => {
    workspaceActions.addMedia([media('a'), media('b', { fps: 24, frameCount: 48, durationSeconds: 2 })])
    assert.equal(stageStore.getState().activeMedia?.id, 'a')
    assert.equal(timelineStore.getState().trimOutFrame, 299)

    timelineActions.seekFrame(120)
    stageActions.setZoomPreset(2)
    workspaceActions.activateMedia('b')

    assert.equal(stageStore.getState().activeMedia?.id, 'b')
    assert.equal(stageStore.getState().zoomPreset, 'fit')
    assert.deepEqual(
      [timelineStore.getState().currentFrame, timelineStore.getState().totalFrames, timelineStore.getState().fps],
      [0, 48, 24],
    )

    workspaceActions.removeMedia('b')
    assert.equal(stageStore.getState().activeMedia?.id, 'a')
    assert.equal(timelineStore.getState().totalFrames, 300)
    workspaceActions.removeMedia('a')
    assert.equal(stageStore.getState().activeMedia, null)
    assert.equal(timelineStore.getState().totalFrames, 0)
  })

  it('does not reset the playhead when an inactive item is added or removed', () => {
    workspaceActions.addMedia(media('a'))
    timelineActions.seekFrame(42)
    workspaceActions.addMedia(media('b'))
    workspaceActions.removeMedia('b')
    assert.equal(timelineStore.getState().currentFrame, 42)
  })
})

describe('Preserved workflow mode controls', () => {
  it('preserves all nine workflow mode options with honest unavailable labels in PresetModePanel', async () => {
    await withStudioServer(async (server) => {
      const { PresetModePanel } = await server.ssrLoadModule('/src/components/upscale/PresetModePanel.tsx')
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
