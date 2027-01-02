/**
 * Browser-picked files (`<input type="file">` picks and drag-and-drop `File`s) become media bin items.
 * Each file plays at once from a blob: URL. When the core is connected it is also copied there, so the
 * core can probe and render it. Kind detection reads the extension first, because browsers leave
 * `File.type` empty for many containers (MKV, TS, VOB, FLV).
 */
import type { MediaBinItem } from '../contracts/opticalStudioContract.ts'
import type { CoreConnection } from '../lib/coreClient.ts'
import { uploadBrowserMediaToCore } from '../lib/previewClient.ts'
import { stageActions, stageStore, trackBlobUrl } from '../stores/index.ts'

export const BROWSER_VIDEO_EXTENSIONS: ReadonlySet<string> = new Set([
  'mp4', 'mkv', 'mov', 'avi', 'webm', 'ts', 'm2ts', 'mts', 'm4v', 'mpg', 'mpeg', 'vob', 'flv', 'wmv',
])

export const BROWSER_IMAGE_EXTENSIONS: ReadonlySet<string> = new Set([
  'png', 'jpg', 'jpeg', 'webp', 'bmp', 'tif', 'tiff',
])

export type BrowserMediaKind = 'video' | 'image'

export function browserFileExtension(name: string): string {
  const dot = name.lastIndexOf('.')
  return dot > 0 && dot < name.length - 1 ? name.slice(dot + 1).toLowerCase() : ''
}

/** Video or image for a browser File, or null when it is neither. The extension wins over the MIME type. */
export function browserMediaKind(file: Pick<File, 'name' | 'type'>): BrowserMediaKind | null {
  const ext = browserFileExtension(file.name)
  if (BROWSER_VIDEO_EXTENSIONS.has(ext)) return 'video'
  if (BROWSER_IMAGE_EXTENSIONS.has(ext)) return 'image'
  if (file.type.startsWith('video/')) return 'video'
  if (file.type.startsWith('image/')) return 'image'
  return null
}

/** blob: and data: paths exist only in this window. The core can probe them once they are staged under a real path. */
export const isBrowserOnlyPath = (path: string): boolean => /^(blob|data):/i.test(path)

/** Whether the core is reachable, so a browser-picked file can be copied to it. */
export function canStageOnCore(connection: CoreConnection): boolean {
  return connection.connected && connection.port !== null && Boolean(connection.sessionToken)
}

/**
 * Adds the supported files to the bin and returns the new items, in pick order. Unsupported files are
 * skipped. A failed core copy leaves the blob item playing; only a real staged path replaces it.
 */
export function stageBrowserFiles(files: readonly File[], connection: CoreConnection): MediaBinItem[] {
  const added: MediaBinItem[] = []
  const copies: Array<{ id: string; file: File }> = []
  for (const file of files) {
    const kind = browserMediaKind(file)
    if (kind === null) continue
    const blobUrl = URL.createObjectURL(file)
    trackBlobUrl(blobUrl)
    const id = crypto.randomUUID()
    added.push({
      id,
      path: blobUrl,
      name: file.name,
      mediaKind: kind,
      width: 0,
      height: 0,
      // Unknown until the element reports them; onLoadedMetadata fills in the real values.
      fps: null,
      frameCount: kind === 'image' ? 1 : 0,
      durationSeconds: null,
      codec: file.type.split('/')[1]?.toUpperCase() ?? null,
      // The blob URL is also the playable fallback while the core path is pending.
      thumbnailUrl: blobUrl,
      sizeBytes: file.size,
    })
    copies.push({ id, file })
  }
  if (added.length === 0) return added
  stageStore.setState({ mediaBin: [...stageStore.getState().mediaBin, ...added] })
  if (canStageOnCore(connection)) {
    for (const { id, file } of copies) {
      void uploadBrowserMediaToCore(connection, file).then((result) => {
        if (result.ok) stageActions.patchMedia(id, { path: result.value.path })
      })
    }
  }
  return added
}
