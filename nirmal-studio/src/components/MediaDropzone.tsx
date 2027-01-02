import { useCallback, useEffect, useRef, useState, type ChangeEvent, type DragEvent, type FormEvent } from 'react'
import { isTauri } from '@tauri-apps/api/core'
import type { DraftSourceItem } from './upscale/types'
import './MediaDropzone.css'

export const VIDEO_FILE_EXTENSIONS = new Set([
  'mp4',
  'mkv',
  'mov',
  'avi',
  'ts',
  'm2ts',
  'mts',
  'webm',
  'wmv',
  'flv',
  'm4v',
  'mpg',
  'mpeg',
  'vob',
])

export const IMAGE_FILE_EXTENSIONS = new Set([
  'png',
  'jpg',
  'jpeg',
  'webp',
])

export const MEDIA_FILE_EXTENSIONS = new Set([
  ...VIDEO_FILE_EXTENSIONS,
  ...IMAGE_FILE_EXTENSIONS,
])

export const MEDIA_ACCEPT =
  'video/*,.mkv,.mp4,.mov,.avi,.ts,.m2ts,.mts,.webm,.wmv,.flv,.m4v,.mpg,.mpeg,.vob,image/png,image/jpeg,image/webp,.png,.jpg,.jpeg,.webp'

export function extractBaseName(path: string): string {
  const trimmed = path.trim().replace(/[\\/]+$/, '')
  if (!trimmed) return ''
  const idx = Math.max(trimmed.lastIndexOf('\\'), trimmed.lastIndexOf('/'))
  return idx >= 0 ? trimmed.slice(idx + 1) : trimmed
}

export function extractParentDirectory(path: string): string {
  const trimmed = path.trim().replace(/[\\/]+$/, '')
  if (!trimmed) return ''
  const idx = Math.max(trimmed.lastIndexOf('\\'), trimmed.lastIndexOf('/'))
  if (idx <= 0) return ''
  return trimmed.slice(0, idx)
}

export function extractVideoExtension(path: string): string {
  const base = extractBaseName(path)
  const dot = base.lastIndexOf('.')
  if (dot <= 0 || dot >= base.length - 1) return 'FILE'
  return base.slice(dot + 1).toUpperCase()
}

export function isLikelyVideoPath(path: string): boolean {
  const ext = extractVideoExtension(path).toLowerCase()
  return VIDEO_FILE_EXTENSIONS.has(ext)
}

export function isLikelyImagePath(path: string): boolean {
  const ext = extractVideoExtension(path).toLowerCase()
  return IMAGE_FILE_EXTENSIONS.has(ext)
}

export function isLikelyMediaPath(path: string): boolean {
  return isLikelyVideoPath(path) || isLikelyImagePath(path)
}

export function deriveDefaultOutputPath(inputPath: string): string {
  const trimmed = inputPath.trim()
  if (!trimmed) return ''
  const sep = trimmed.includes('\\') ? '\\' : '/'
  const dir = extractParentDirectory(trimmed)
  const base = extractBaseName(trimmed)
  const dot = base.lastIndexOf('.')
  const stem = dot > 0 ? base.slice(0, dot) : base
  const ext = isLikelyImagePath(trimmed) && dot > 0 ? base.slice(dot) : '.mkv'
  const outName = `${stem}-restored${ext}`
  return dir ? `${dir}${sep}${outName}` : outName
}

export function deriveDefaultOutputFolder(inputPath: string): string {
  const trimmed = inputPath.trim()
  if (!trimmed) return ''
  const sep = trimmed.includes('\\') ? '\\' : '/'
  const dir = extractParentDirectory(trimmed)
  return dir ? `${dir}${sep}nirmal-output` : 'nirmal-output'
}

export interface MediaDropzoneProps {
  variant: 'scan' | 'workflow' | 'overview'
  sources: DraftSourceItem[]
  primarySourcePath?: string
  modeLabel?: string
  canSubmit?: boolean
  submitBlocker?: string | null
  onBrowseFiles: () => void
  onBrowseFolder: () => void
  onAddPaths: (paths: string[], kind: 'file' | 'directory') => void
  /** Browser picks and drops carry bytes, not disk paths. When wired, these Files are staged instead of named. */
  onPickBrowserFiles?: (files: File[]) => void
  onRemoveSource?: (id: string) => void
  onClearSources?: () => void
  onSubmitSingle?: () => void
  onSubmitBatch?: () => void
  onOpenQueue?: () => void
}

export function MediaDropzone({
  variant,
  sources,
  primarySourcePath = '',
  modeLabel,
  canSubmit = false,
  submitBlocker = null,
  onBrowseFiles,
  onBrowseFolder,
  onAddPaths,
  onPickBrowserFiles,
  onRemoveSource,
  onClearSources,
  onSubmitSingle,
  onSubmitBatch,
  onOpenQueue,
}: MediaDropzoneProps) {
  const [dragging, setDragging] = useState(false)
  const [manualOpen, setManualOpen] = useState(false)
  const [manualPath, setManualPath] = useState('')
  const [dropNotice, setDropNotice] = useState<string | null>(null)
  const fileInputRef = useRef<HTMLInputElement | null>(null)
  const onAddPathsRef = useRef(onAddPaths)
  useEffect(() => {
    onAddPathsRef.current = onAddPaths
  }, [onAddPaths])
  const desktopShell = typeof window !== 'undefined' && isTauri()

  // Native Tauri drag-and-drop gives full local Windows file paths when users drag from Explorer.
  useEffect(() => {
    if (!desktopShell) return
    let active = true
    let unlisten: (() => void) | null = null

    void import('@tauri-apps/api/webview')
      .then(async ({ getCurrentWebview }) => {
        if (!active) return
        const dispose = await getCurrentWebview().onDragDropEvent((event) => {
          if (!active) return
          const payload = event.payload
          if (payload.type === 'enter' || payload.type === 'over') {
            setDragging(true)
          } else if (payload.type === 'leave') {
            setDragging(false)
          } else if (payload.type === 'drop') {
            setDragging(false)
            const droppedPaths = payload.paths.filter((p) => p.trim().length > 0)
            if (droppedPaths.length > 0) {
              onAddPathsRef.current(droppedPaths, 'file')
              setDropNotice(`Added ${droppedPaths.length} dropped ${droppedPaths.length === 1 ? 'item' : 'items'} from Explorer.`)
            }
          }
        })
        if (!active) {
          dispose()
        } else {
          unlisten = dispose
        }
      })
      .catch(() => {
        // Fallback to native file picker buttons if webview drag-drop API is unavailable.
      })

    return () => {
      active = false
      if (unlisten) {
        unlisten()
        unlisten = null
      }
    }
  }, [desktopShell])

  const handleBrowseClick = useCallback(() => {
    if (desktopShell) {
      onBrowseFiles()
      return
    }
    fileInputRef.current?.click()
  }, [desktopShell, onBrowseFiles])

  const handleHtmlFileInput = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => {
      const files = Array.from(event.currentTarget.files ?? [])
      if (files.length === 0) return
      // Browser picks report their staged count from the media bin, so this clears any stale notice instead of a raw count.
      if (onPickBrowserFiles) {
        onPickBrowserFiles(files)
        setDropNotice(null)
        event.currentTarget.value = ''
        return
      }
      const resolvedPaths = files.map((file) => {
        const maybePath = (file as File & { path?: string }).path
        return maybePath && maybePath.trim().length > 0 ? maybePath : file.name
      })
      onAddPaths(resolvedPaths, 'file')
      setDropNotice(
        desktopShell
          ? `Selected ${resolvedPaths.length} media file(s).`
          : `Added ${resolvedPaths.length} file(s) in browser preview. Use the Nirmal Studio desktop app for direct local Windows disk paths.`,
      )
      event.currentTarget.value = ''
    },
    [desktopShell, onAddPaths, onPickBrowserFiles],
  )

  const handleDragOver = useCallback((event: DragEvent<HTMLDivElement>) => {
    event.preventDefault()
    event.stopPropagation()
    setDragging(true)
  }, [])

  const handleDragLeave = useCallback((event: DragEvent<HTMLElement>) => {
    event.preventDefault()
    event.stopPropagation()
    const related = event.relatedTarget
    if (related instanceof Node && event.currentTarget.contains(related)) {
      return
    }
    setDragging(false)
  }, [])

  const handleDrop = useCallback(
    (event: DragEvent<HTMLDivElement>) => {
      event.preventDefault()
      event.stopPropagation()
      setDragging(false)
      if (desktopShell) {
        // Tauri's onDragDropEvent handles full OS paths cleanly.
        return
      }
      const files = Array.from(event.dataTransfer?.files ?? [])
      if (files.length === 0) return
      // Browser drops report their staged count from the media bin, so this clears any stale notice instead of a raw count.
      if (onPickBrowserFiles) {
        onPickBrowserFiles(files)
        setDropNotice(null)
        return
      }
      const paths = files.map((file) => {
        const maybePath = (file as File & { path?: string }).path
        return maybePath && maybePath.trim().length > 0 ? maybePath : file.name
      })
      onAddPaths(paths, 'file')
      setDropNotice(`Added ${paths.length} dropped file(s).`)
    },
    [desktopShell, onAddPaths, onPickBrowserFiles],
  )

  const handleManualSubmit = useCallback(
    (event: FormEvent) => {
      event.preventDefault()
      const trimmed = manualPath.trim()
      if (!trimmed) return
      const looksLikeFile = !trimmed.endsWith('\\') && !trimmed.endsWith('/') && isLikelyMediaPath(trimmed)
      onAddPaths([trimmed], looksLikeFile ? 'file' : 'directory')
      setManualPath('')
      setDropNotice(`Added ${extractBaseName(trimmed) || trimmed}.`)
    },
    [manualPath, onAddPaths],
  )

  const titleText =
    variant === 'scan'
      ? 'Drop a video to scan, or browse from disk'
      : variant === 'workflow'
        ? 'Upload videos for processing'
        : 'Drop video files to start restoring'

  const subtitleText =
    variant === 'scan'
      ? 'Supports MKV, MP4, TS, M2TS, MOV, AVI, and WebM. Automatically fills source & output paths. Also accepts PNG, JPG, JPEG, and WebP images for Turbo restoration.'
      : 'Drag & drop videos from Windows Explorer (or PNG, JPG, JPEG, WebP images for Turbo restoration), browse files or folders, and process directly from this workspace.'

  const singleFileReady = sources.length === 1 && sources[0]?.kind === 'file'

  return (
    <section
      className={`m3-dropzone-shell m3-dropzone-${variant}${dragging ? ' m3-dropzone-active' : ''}`}
      aria-label="Video media uploader"
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
    >
      <input
        ref={fileInputRef}
        type="file"
        tabIndex={-1}
        className="visually-hidden"
        accept={MEDIA_ACCEPT}
        multiple={variant !== 'scan'}
        onChange={handleHtmlFileInput}
        aria-label="Choose video files from disk"
      />

      <div className="m3-dropzone-main">
        <div className="m3-dropzone-icon-wrap" aria-hidden="true">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
            <path d="M12 16V4" />
            <path d="m7 9 5-5 5 5" />
            <path d="M20 16.5v2a1.5 1.5 0 0 1-1.5 1.5h-13A1.5 1.5 0 0 1 4 18.5v-2" />
          </svg>
        </div>

        <div className="m3-dropzone-copy">
          <div className="m3-dropzone-title-row">
            <h3>{titleText}</h3>
            <span className="m3-dropzone-count-pill">
              {sources.length > 0
                ? `${sources.length} ${sources.length === 1 ? 'source' : 'sources'} loaded`
                : primarySourcePath
                  ? '1 path loaded'
                  : 'No media loaded'}
            </span>
          </div>
          <p>{subtitleText}</p>
        </div>

        <div className="m3-dropzone-actions">
          <button
            type="button"
            className="m3-btn-primary m3-upload-primary-btn"
            onClick={handleBrowseClick}
          >
            <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d="M10 13V4" />
              <path d="m6.5 7.5 3.5-3.5 3.5 3.5" />
              <path d="M4 14.5v1a1.5 1.5 0 0 0 1.5 1.5h9a1.5 1.5 0 0 0 1.5-1.5v-1" />
            </svg>
            <span>{variant === 'scan' ? 'Browse video…' : 'Upload videos'}</span>
          </button>

          {variant !== 'scan' && (
            <button
              type="button"
              className="m3-btn-tonal"
              onClick={onBrowseFolder}
            >
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z" />
              </svg>
              <span>Add folder</span>
            </button>
          )}

          <button
            type="button"
            className="m3-btn-ghost"
            onClick={() => setManualOpen((prev) => !prev)}
            aria-expanded={manualOpen}
          >
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <rect x="9" y="3" width="6" height="4" rx="1" />
              <path d="M9 5H7a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V7a2 2 0 0 0-2-2h-2" />
            </svg>
            <span>{manualOpen ? 'Hide path input' : 'Paste path'}</span>
          </button>
        </div>
      </div>

      {manualOpen && (
        <form className="m3-dropzone-manual-form" onSubmit={handleManualSubmit}>
          <input
            type="text"
            value={manualPath}
            onChange={(event) => setManualPath(event.currentTarget.value)}
            placeholder="Paste full Windows path, e.g. F:\Videos\clip.mkv or F:\Videos\BatchFolder"
            aria-label="Paste local video or folder path"
            autoComplete="off"
          />
          <button type="submit" className="m3-btn-tonal" disabled={!manualPath.trim()}>
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d="M12 5v14" />
              <path d="M5 12h14" />
            </svg>
            <span>Add path</span>
          </button>
        </form>
      )}

      {sources.length > 0 && (
        <div className="m3-dropzone-chips-area">
          <div className="m3-dropzone-chips-header">
            <span className="m3-dropzone-chips-label">Loaded media queue ({sources.length})</span>
            {onClearSources && sources.length > 1 && (
              <button type="button" className="m3-link-btn" onClick={onClearSources}>
                Clear all
              </button>
            )}
          </div>
          <ul className="m3-media-chip-list">
            {sources.map((item) => {
              const ext = item.kind === 'directory' ? 'DIR' : extractVideoExtension(item.path)
              const name = extractBaseName(item.path) || item.path
              const dir = extractParentDirectory(item.path)
              return (
                <li key={item.id} className="m3-media-chip" title={item.path}>
                  <span className={`m3-media-chip-ext${item.kind === 'directory' ? ' m3-media-chip-ext-dir' : ''}`}>
                    {ext}
                  </span>
                  <div className="m3-media-chip-meta">
                    <strong>{name}</strong>
                    {dir && <span>{dir}</span>}
                  </div>
                  {onRemoveSource && (
                    <button
                      type="button"
                      className="m3-media-chip-remove"
                      onClick={() => onRemoveSource(item.id)}
                      aria-label={`Remove ${name}`}
                      title="Remove source"
                    >
                      ×
                    </button>
                  )}
                </li>
              )
            })}
          </ul>
        </div>
      )}

      {variant === 'workflow' && (
        <div className="m3-dropzone-runbar">
          <div className="m3-dropzone-runbar-meta">
            <span className="m3-runbar-mode-pill">Mode: {modeLabel ?? 'Upscale Only'}</span>
            {submitBlocker && <span className="m3-runbar-blocker">{submitBlocker}</span>}
          </div>
          <div className="m3-dropzone-runbar-actions">
            {onSubmitSingle && (
              <button
                type="button"
                className="m3-btn-primary"
                disabled={!canSubmit || !singleFileReady}
                onClick={onSubmitSingle}
                title={
                  !singleFileReady
                    ? 'Load exactly 1 video file to run a single job'
                    : submitBlocker ?? 'Start processing this video now'
                }
              >
                Start single job
              </button>
            )}
            {onSubmitBatch && (
              <button
                type="button"
                className="m3-btn-tonal"
                disabled={!canSubmit || sources.length === 0}
                onClick={onSubmitBatch}
                title={submitBlocker ?? 'Submit all loaded sources as a batch'}
              >
                Submit batch ({sources.length})
              </button>
            )}
            {onOpenQueue && (
              <button type="button" className="m3-btn-ghost" onClick={onOpenQueue}>
                Open Queue →
              </button>
            )}
          </div>
        </div>
      )}

      {dropNotice && (
        <p className="m3-dropzone-notice" role="status">
          {dropNotice}
        </p>
      )}
    </section>
  )
}
