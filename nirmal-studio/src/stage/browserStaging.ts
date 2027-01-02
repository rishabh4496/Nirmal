/**
 * Browser-picked files (`<input type="file">` picks and drag-and-drop `File`s) become media bin items.
 * Each file plays at once from a blob: URL. When the core is connected it is also copied there, so the
 * core can probe and render it. Kind detection reads the extension first, because browsers leave
 * `File.type` empty for many containers (MKV, TS, VOB, FLV).
 */
import type { MediaBinItem } from '../contracts/opticalStudioContract.ts'
import type { CoreConnection } from '../lib/coreClient.ts'
import { probeMediaPreview, uploadBrowserMediaToCore } from '../lib/previewClient.ts'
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

/** Browser Files still waiting for a core copy, keyed by their blob URL. Bounded so memory cannot grow unchecked. */
export const MAX_PENDING_BROWSER_FILES = 32
const pendingBrowserFiles = new Map<string, File>()
const retryInFlight = new Set<string>()

function rememberPendingFile(blobUrl: string, file: File): void {
  pendingBrowserFiles.delete(blobUrl)
  pendingBrowserFiles.set(blobUrl, file)
  while (pendingBrowserFiles.size > MAX_PENDING_BROWSER_FILES) {
    const oldest = pendingBrowserFiles.keys().next().value
    if (oldest === undefined) break
    pendingBrowserFiles.delete(oldest)
  }
}

/** Drops cached Files whose blob URL no bin or stage item references any more, the same rule pruneBlobUrls uses. */
function prunePendingBrowserFiles(): void {
  if (pendingBrowserFiles.size === 0) return
  const { mediaBin, activeMedia } = stageStore.getState()
  const live = new Set<string>()
  for (const item of activeMedia ? [...mediaBin, activeMedia] : mediaBin) {
    live.add(item.path)
    if (item.thumbnailUrl) live.add(item.thumbnailUrl)
  }
  for (const url of [...pendingBrowserFiles.keys()]) {
    if (!live.has(url)) pendingBrowserFiles.delete(url)
  }
}

/**
 * Adds the supported files to the bin and returns the new items, in pick order. Unsupported files are
 * skipped. A failed core copy leaves the blob item playing; only a real staged path replaces it.
 */
export function stageBrowserFiles(files: readonly File[], connection: CoreConnection): MediaBinItem[] {
  const added: MediaBinItem[] = []
  const copies: Array<{ id: string; file: File; blobUrl: string }> = []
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
    copies.push({ id, file, blobUrl })
  }
  if (added.length === 0) return added
  stageStore.setState({ mediaBin: [...stageStore.getState().mediaBin, ...added] })
  for (const { id, file, blobUrl } of copies) {
    if (!canStageOnCore(connection)) {
      rememberPendingFile(blobUrl, file)
      continue
    }
    void uploadBrowserMediaToCore(connection, file).then((result) => {
      if (result.ok) stageActions.patchMedia(id, { path: result.value.path })
      else rememberPendingFile(blobUrl, file)
    })
  }
  return added
}

/**
 * Copies bin clips that are still browser-only to the core, once it is connected. A successful copy swaps the
 * blob path for the staged core path and refreshes the probed metadata. Returns how many clips were staged.
 */
export async function retryPendingBrowserUploads(connection: CoreConnection): Promise<number> {
  prunePendingBrowserFiles()
  if (!canStageOnCore(connection)) return 0
  const targets = stageStore.getState().mediaBin.filter((item) => isBrowserOnlyPath(item.path) && pendingBrowserFiles.has(item.path))
  let staged = 0
  for (const item of targets) {
    const blobUrl = item.path
    const file = pendingBrowserFiles.get(blobUrl)
    if (!file || retryInFlight.has(blobUrl)) continue
    retryInFlight.add(blobUrl)
    try {
      const upload = await uploadBrowserMediaToCore(connection, file)
      if (!upload.ok) continue
      pendingBrowserFiles.delete(blobUrl)
      stageActions.patchMedia(item.id, { path: upload.value.path })
      const probe = await probeMediaPreview(connection, upload.value.path)
      if (probe.ok) {
        const { width, height, fps, frameCount, durationSeconds, codec, sizeBytes } = probe.value
        stageActions.patchMedia(item.id, { width, height, fps, frameCount, durationSeconds, codec, sizeBytes: sizeBytes ?? null })
      }
      staged += 1
    } finally {
      retryInFlight.delete(blobUrl)
    }
  }
  return staged
}
