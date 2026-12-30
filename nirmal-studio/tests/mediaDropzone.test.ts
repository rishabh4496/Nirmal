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

describe('MediaDropzone path helpers and SSR UI', () => {
  it('derives clean Windows default output paths and folders', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/MediaDropzone.tsx')
      assert.equal(mod.extractBaseName('F:\\Videos\\demo_clip.mp4'), 'demo_clip.mp4')
      assert.equal(mod.extractParentDirectory('F:\\Videos\\demo_clip.mp4'), 'F:\\Videos')
      assert.equal(mod.extractVideoExtension('F:\\Videos\\demo_clip.ts'), 'TS')
      assert.equal(mod.isLikelyVideoPath('F:\\Videos\\demo_clip.mkv'), true)
      assert.equal(mod.isLikelyVideoPath('F:\\Videos\\notes.txt'), false)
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
