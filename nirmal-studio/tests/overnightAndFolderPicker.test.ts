import assert from 'node:assert/strict'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { after, afterEach, before, beforeEach, describe, it, mock } from 'node:test'
import { createServer } from 'vite'

import type { SourcePathInspection } from '../src/lib/upscalePicker.ts'

type PickerModule = typeof import('../src/lib/upscalePicker.ts')
type SidebarModule = typeof import('../src/layout/MediaBinSidebar.tsx')
type DrawerModule = typeof import('../src/drawers/OvernightQueueDrawer.tsx')
type StoresModule = typeof import('../src/stores/index.ts')

const OFFLINE_CONNECTION = {
  connected: false,
  port: null,
  sessionToken: null,
  statusMessage: 'Offline',
}

let server: Awaited<ReturnType<typeof createServer>>
let picker: PickerModule
let sidebar: SidebarModule
let drawer: DrawerModule
let stores: StoresModule

const originalWindow = Object.getOwnPropertyDescriptor(globalThis, 'window')

function setTauriMock(handler: ((cmd: string, args: unknown) => unknown) | null) {
  if (!handler) {
    if (originalWindow) {
      Object.defineProperty(globalThis, 'window', originalWindow)
    } else {
      Reflect.deleteProperty(globalThis, 'window')
    }
    Reflect.deleteProperty(globalThis, '__TAURI_INTERNALS__')
    Reflect.deleteProperty(globalThis, 'isTauri')
    return
  }
  const internals = {
    invoke: async (cmd: string, args?: unknown) => handler(cmd, args),
    transformCallback: () => 0,
    convertFileSrc: (path: string) => path,
  }
  Object.defineProperty(globalThis, 'isTauri', {
    configurable: true,
    writable: true,
    value: true,
  })
  Object.defineProperty(globalThis, '__TAURI_INTERNALS__', {
    configurable: true,
    writable: true,
    value: internals,
  })
  Object.defineProperty(globalThis, 'window', {
    configurable: true,
    writable: true,
    value: { __TAURI_INTERNALS__: internals, isTauri: true },
  })
}

const inspectionFor = (path: string, overrides: Partial<SourcePathInspection> = {}): SourcePathInspection => ({
  path,
  is_absolute: true,
  exists: true,
  kind: 'file',
  is_reparse_point: false,
  note: null,
  ...overrides,
})

before(async () => {
  server = await createServer({
    root: new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1'),
    logLevel: 'silent',
    appType: 'custom',
    server: { middlewareMode: true, hmr: false, ws: false },
  })
  picker = await server.ssrLoadModule('/src/lib/upscalePicker.ts') as PickerModule
  sidebar = await server.ssrLoadModule('/src/layout/MediaBinSidebar.tsx') as SidebarModule
  drawer = await server.ssrLoadModule('/src/drawers/OvernightQueueDrawer.tsx') as DrawerModule
  stores = await server.ssrLoadModule('/src/stores/index.ts') as StoresModule
})

after(async () => {
  setTauriMock(null)
  await server.close()
})

beforeEach(() => {
  stores.queueActions.reset()
  stores.stageStore.setState({ mediaBin: [], activeMedia: null })
})

afterEach(() => {
  setTauriMock(null)
  stores.queueActions.reset()
  mock.timers.reset()
})

describe('upscalePicker folder enumeration', () => {
  it('preserves all existing exports and adds listUpscaleFolderMedia', () => {
    for (const name of [
      'pickUpscaleFiles',
      'pickUpscaleFolder',
      'pickOutputDirectory',
      'inspectUpscaleSourcePath',
      'listUpscaleFolderMedia',
    ] as const) {
      assert.equal(typeof picker[name], 'function', `expected ${name} export`)
    }
  })

  it('returns unavailable outside Tauri desktop shell', async () => {
    setTauriMock(null)
    const result = await picker.listUpscaleFolderMedia('F:\\Videos')
    assert.equal(result.status, 'unavailable')
    assert.deepEqual(result.paths, [])
    assert.match(result.message ?? '', /desktop shell/i)
  })

  it('invokes list_upscale_folder_media in Tauri and handles empty/error responses', async () => {
    const calls: Array<{ cmd: string; args: unknown }> = []
    setTauriMock((cmd, args) => {
      calls.push({ cmd, args })
      if ((args as { path?: string }).path === 'F:\\Videos\\Empty') return []
      if ((args as { path?: string }).path === '\\\\server\\share') {
        throw new Error('UNC and network paths are not accepted.')
      }
      return ['F:\\Videos\\a.mp4', 'F:\\Videos\\b.tiff']
    })

    const selected = await picker.listUpscaleFolderMedia('F:\\Videos')
    assert.deepEqual(selected, {
      status: 'selected',
      paths: ['F:\\Videos\\a.mp4', 'F:\\Videos\\b.tiff'],
      message: null,
    })

    const empty = await picker.listUpscaleFolderMedia('F:\\Videos\\Empty')
    assert.equal(empty.status, 'selected')
    assert.deepEqual(empty.paths, [])
    assert.match(empty.message ?? '', /No supported media files/)

    const rejected = await picker.listUpscaleFolderMedia('\\\\server\\share')
    assert.equal(rejected.status, 'error')
    assert.match(rejected.message ?? '', /UNC/)

    const blank = await picker.listUpscaleFolderMedia('   ')
    assert.equal(blank.status, 'error')
    assert.equal(calls.length, 3)
    assert.deepEqual(calls[0], { cmd: 'list_upscale_folder_media', args: { path: 'F:\\Videos' } })
  })
})

describe('MediaBinSidebar folder resolution', () => {
  it('recognizes all supported video and still-image extensions including bmp/tif/tiff', () => {
    for (const file of ['a.mp4', 'b.mkv', 'c.mov', 'd.avi', 'e.webm', 'f.ts', 'g.m4v']) {
      assert.equal(sidebar.isSupportedMediaPath(`F:\\Media\\${file}`), true)
      assert.equal(sidebar.isSupportedImagePath(`F:\\Media\\${file}`), false)
    }
    for (const img of ['a.png', 'b.jpg', 'c.jpeg', 'd.webp', 'e.bmp', 'f.tif', 'g.tiff']) {
      assert.equal(sidebar.isSupportedMediaPath(`F:\\Media\\${img}`), true)
      assert.equal(sidebar.isSupportedImagePath(`F:\\Media\\${img}`), true)
    }
    assert.equal(sidebar.isSupportedMediaPath('F:\\Media\\notes.txt'), false)
  })

  it('enumerates picked folders in desktop mode and notes the 512-file cap', async () => {
    const capped = Array.from({ length: 512 }, (_, i) => `F:\\Batch\\frame_${String(i).padStart(4, '0')}.png`)
    const result = await sidebar.resolveMediaBinPaths(['F:\\Batch'], 'directory', {
      isDesktop: true,
      listFolderMedia: async () => ({ status: 'selected', paths: capped, message: null }),
    })
    assert.equal(result.files.length, 512)
    assert.match(result.notice ?? '', /Added 512 from Batch \(capped at 512\)/)
  })

  it('enumerates dropped folders even when the folder name contains a dot and skips reparse points', async () => {
    const listed: string[] = []
    const result = await sidebar.resolveMediaBinPaths(
      ['F:\\Videos\\season.1', 'F:\\Videos\\clip.mp4', 'F:\\Videos\\link_dir', 'F:\\Videos\\readme.txt'],
      'file',
      {
        isDesktop: true,
        inspectPath: async (path) => {
          if (path.endsWith('season.1')) return inspectionFor(path, { kind: 'directory' })
          if (path.endsWith('link_dir')) {
            return inspectionFor(path, { kind: 'invalid', is_reparse_point: true, note: 'Reparse points are skipped.' })
          }
          return inspectionFor(path, { kind: 'file' })
        },
        listFolderMedia: async (path) => {
          listed.push(path)
          return { status: 'selected', paths: [`${path}\\ep1.mkv`, `${path}\\still.tif`], message: null }
        },
      },
    )
    assert.deepEqual(listed, ['F:\\Videos\\season.1'])
    assert.deepEqual(result.files, [
      'F:\\Videos\\season.1\\ep1.mkv',
      'F:\\Videos\\season.1\\still.tif',
      'F:\\Videos\\clip.mp4',
    ])
    assert.match(result.notice ?? '', /Added 2 from season\.1/)
    assert.match(result.notice ?? '', /Reparse points are skipped/)
    assert.match(result.notice ?? '', /readme\.txt/)
  })

  it('reports desktop-only folder import gracefully outside Tauri', async () => {
    const result = await sidebar.resolveMediaBinPaths(['F:\\Videos\\Batch'], 'directory', {
      isDesktop: false,
    })
    assert.deepEqual(result.files, [])
    assert.match(result.notice ?? '', /desktop app/i)
  })
})

describe('Overnight sleep bridge', () => {
  it('invokes request_system_sleep and reports false or error honestly', async () => {
    const commands: string[] = []
    assert.equal(await drawer.requestSystemSleep(async (cmd) => {
      commands.push(cmd)
      return true
    }), null)
    assert.deepEqual(commands, ['request_system_sleep'])

    assert.match(
      (await drawer.requestSystemSleep(async () => false)) ?? '',
      /left awake/,
    )
    assert.match(
      (await drawer.requestSystemSleep(async () => { throw new Error('denied') })) ?? '',
      /denied.*left awake/,
    )
    assert.match((await drawer.requestSystemSleep()) ?? '', /desktop app/)
  })

  it('invokes request_system_sleep via global Tauri bridge when present', async () => {
    const calls: string[] = []
    setTauriMock((cmd) => {
      calls.push(cmd)
      return true
    })
    assert.equal(await drawer.requestSystemSleep(), null)
    assert.deepEqual(calls, ['request_system_sleep'])
  })

  it('shows desktop sleep info notice in Tauri and fallback warning in browser preview', () => {
    stores.queueActions.setOvernight({ enabled: true, postQueueAction: 'sleep' })

    setTauriMock(null)
    const browserHtml = renderToStaticMarkup(createElement(drawer.OvernightQueueDrawer, {
      connection: OFFLINE_CONNECTION,
      open: true,
      onClose: () => {},
    }))
    assert.match(browserHtml, /data-tone="warning"/)
    assert.match(browserHtml, /PC will stay awake/)

    setTauriMock(() => true)
    const desktopHtml = renderToStaticMarkup(createElement(drawer.OvernightQueueDrawer, {
      connection: OFFLINE_CONNECTION,
      open: true,
      onClose: () => {},
    }))
    assert.match(desktopHtml, /data-tone="info"/)
    assert.match(desktopHtml, /request Windows sleep/)
  })
})
