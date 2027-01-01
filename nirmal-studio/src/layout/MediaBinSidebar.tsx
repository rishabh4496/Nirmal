import { useEffect, useRef, useState } from 'react'
import { isTauri } from '@tauri-apps/api/core'
import { MediaDropzone, extractBaseName, isLikelyImagePath, isLikelyMediaPath } from '../components/MediaDropzone.tsx'
import type { DraftSourceItem } from '../components/upscale/types.ts'
import type { MediaBinItem } from '../contracts/opticalStudioContract.ts'
import type { CoreConnection } from '../lib/coreClient.ts'
import { probeMediaPreview } from '../lib/previewClient.ts'
import {
  inspectUpscaleSourcePath,
  listUpscaleFolderMedia,
  pickUpscaleFiles,
  pickUpscaleFolder,
  type PickerResult,
  type SourcePathInspection,
} from '../lib/upscalePicker.ts'
import { stageStore, useStageStore } from '../stores/stageStore.ts'
import { timelineStore } from '../stores/timelineStore.ts'

export interface MediaBinSidebarProps {
  connection: CoreConnection
}

const FOLDER_ENUM_CAP = 512
const EXTRA_IMAGE_EXT = new Set(['bmp', 'tif', 'tiff'])
const samePath = (a: string, b: string) => a.replace(/\//g, '\\').toLowerCase() === b.replace(/\//g, '\\').toLowerCase()

function fileExtension(path: string): string {
  const base = extractBaseName(path)
  const dot = base.lastIndexOf('.')
  return dot > 0 && dot < base.length - 1 ? base.slice(dot + 1).toLowerCase() : ''
}

export function isSupportedImagePath(path: string): boolean {
  return isLikelyImagePath(path) || EXTRA_IMAGE_EXT.has(fileExtension(path))
}

export function isSupportedMediaPath(path: string): boolean {
  return isLikelyMediaPath(path) || EXTRA_IMAGE_EXT.has(fileExtension(path))
}

export interface FolderImportDeps {
  isDesktop: boolean
  inspectPath: (path: string) => Promise<SourcePathInspection>
  listFolderMedia: (path: string) => Promise<PickerResult>
}

export interface ResolveMediaPathsResult {
  files: string[]
  notice: string | null
}

/** Resolves picked or dropped file/folder paths, enumerating local folders via Tauri when available. */
export async function resolveMediaBinPaths(
  paths: string[],
  kind: 'file' | 'directory',
  deps?: Partial<FolderImportDeps>,
): Promise<ResolveMediaPathsResult> {
  const isDesktop = deps?.isDesktop ?? (typeof window !== 'undefined' && isTauri())
  const inspectPath = deps?.inspectPath ?? inspectUpscaleSourcePath
  const listFolderMedia = deps?.listFolderMedia ?? listUpscaleFolderMedia
  const files: string[] = []
  const skipped: string[] = []
  const notes: string[] = []
  const folderCounts: string[] = []

  const collectFolder = async (folderPath: string) => {
    const label = extractBaseName(folderPath) || folderPath
    if (!isDesktop) {
      notes.push(`Folder import (${label}) requires the Nirmal Studio desktop app.`)
      return
    }
    const result = await listFolderMedia(folderPath)
    if (result.status !== 'selected') {
      notes.push(result.message ?? `Could not read folder ${label}.`)
      return
    }
    if (result.paths.length === 0) {
      notes.push(`No supported media files found in ${label}.`)
      return
    }
    files.push(...result.paths)
    const capNote = result.paths.length >= FOLDER_ENUM_CAP ? ` (capped at ${FOLDER_ENUM_CAP})` : ''
    folderCounts.push(`${result.paths.length} from ${label}${capNote}`)
  }

  for (const rawPath of paths) {
    const path = rawPath.trim()
    if (!path) continue
    if (kind === 'directory') {
      await collectFolder(path)
      continue
    }
    if (isSupportedMediaPath(path)) {
      files.push(path)
      continue
    }
    if (isDesktop) {
      const inspection = await inspectPath(path)
      if (inspection.kind === 'directory') {
        await collectFolder(path)
        continue
      }
      if (inspection.is_reparse_point) {
        notes.push(inspection.note ?? `Skipped reparse point ${extractBaseName(path) || path}.`)
        continue
      }
    }
    skipped.push(extractBaseName(path) || path)
  }

  if (folderCounts.length > 0) notes.unshift(`Added ${folderCounts.join(', ')}.`)
  if (skipped.length > 0) {
    notes.push(
      isDesktop
        ? `Not added: ${skipped.join(', ')}. Unsupported file type.`
        : `Not added: ${skipped.join(', ')}. Folder import requires the desktop app.`,
    )
  }
  return { files, notice: notes.length > 0 ? notes.join(' ') : null }
}

function timelineFor(item: MediaBinItem | null) {
  const totalFrames = item?.frameCount ?? 0
  return {
    totalFrames,
    fps: item?.fps || 24,
    durationSeconds: item?.durationSeconds ?? 0,
    trimInFrame: 0,
    trimOutFrame: Math.max(0, totalFrames - 1),
  }
}

/** Makes `item` the stage and timeline subject, discarding edits that belonged to the previous clip. */
export function activateMedia(item: MediaBinItem | null) {
  stageStore.setState({
    activeMedia: item, livePreviewUrl: null, livePreviewTier: null, livePreviewElapsedMs: null, instantPhase: 'idle',
    manualStrokes: [], cropBox: null, pinnedSnapshotA: null, pinnedSnapshotB: null,
    zoom: 1, zoomPreset: 'fit', panX: 0, panY: 0,
  })
  timelineStore.setState({ currentFrame: 0, currentTimeSeconds: 0, isPlaying: false, isScrubbing: false, spans: [], selectedSpanId: null, ...timelineFor(item) })
}

function applyProbe(id: string, patch: Partial<MediaBinItem>) {
  const { mediaBin, activeMedia } = stageStore.getState()
  if (!mediaBin.some((item) => item.id === id)) return
  const nextBin = mediaBin.map((item) => (item.id === id ? { ...item, ...patch } : item))
  const active = activeMedia?.id === id ? nextBin.find((item) => item.id === id) ?? null : activeMedia
  stageStore.setState({ mediaBin: nextBin, activeMedia: active })
  if (activeMedia?.id === id) timelineStore.setState(timelineFor(active))
}

const BIN_STYLES = `
.op-media-bin { display: flex; flex-direction: column; gap: 10px; min-width: 0; min-height: 0; overflow: auto; padding: 10px; color: var(--nrm-text-primary, #f2f4f6); font-size: 12px; }
.op-media-bin .m3-dropzone-shell { padding: 10px; }
.op-media-bin .m3-dropzone-main { display: flex; flex-direction: column; align-items: stretch; gap: 8px; }
.op-media-bin .m3-dropzone-actions { display: flex; flex-wrap: wrap; gap: 6px; }
.op-media-bin .m3-dropzone-chips-area, .op-media-bin .m3-dropzone-copy p, .op-media-bin .m3-dropzone-icon-wrap { display: none; }
.op-media-list { display: grid; gap: 6px; margin: 0; padding: 0; list-style: none; }
.op-media-item { display: flex; align-items: stretch; border: 1px solid var(--nrm-border, #3b4249); border-radius: 6px; background: var(--nrm-bg-panel, #202428); }
.op-media-item[data-active="true"] { border-color: var(--nrm-accent, #79bfff); }
.op-media-select { display: grid; flex: 1; min-width: 0; gap: 4px; padding: 7px 8px; border: 0; color: inherit; background: transparent; font: inherit; text-align: left; cursor: pointer; }
.op-media-name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-weight: 600; }
.op-media-badges { display: flex; flex-wrap: wrap; gap: 4px; }
.op-media-badges span { padding: 1px 5px; border: 1px solid var(--nrm-border, #3b4249); border-radius: 4px; color: var(--nrm-text-muted, #a8b0b8); font-size: 10px; }
.op-media-remove { width: 28px; border: 0; color: var(--nrm-text-muted, #a8b0b8); background: transparent; cursor: pointer; }
.op-media-note { margin: 0; color: var(--nrm-text-muted, #a8b0b8); }
`

export function mediaBadges(item: MediaBinItem): string[] {
  const badges = [item.mediaKind === 'image' ? 'Image' : 'Video']
  if (item.width > 0 && item.height > 0) badges.push(`${item.width}×${item.height}`)
  if (item.codec) badges.push(item.codec.toUpperCase())
  if (item.mediaKind === 'video' && item.fps) badges.push(`${Number(item.fps.toFixed(2))} fps`)
  return badges
}

export function MediaBinSidebar({ connection }: MediaBinSidebarProps) {
  const mediaBin = useStageStore((state) => state.mediaBin)
  const activeId = useStageStore((state) => state.activeMedia?.id ?? null)
  const [notice, setNotice] = useState<string | null>(null)
  const [errors, setErrors] = useState<Record<string, string>>({})
  const probing = useRef(new Set<string>())
  const mountedRef = useRef(true)

  useEffect(() => {
    mountedRef.current = true
    return () => { mountedRef.current = false }
  }, [])

  // Probes anything still unmeasured, including files added before the core came up.
  useEffect(() => {
    if (!connection.connected) return
    for (const item of mediaBin) {
      if (item.width > 0 || errors[item.id] || probing.current.has(item.id)) continue
      probing.current.add(item.id)
      void probeMediaPreview(connection, item.path).then((result) => {
        probing.current.delete(item.id)
        if (!mountedRef.current) return
        if (!result.ok) {
          setErrors((previous) => ({ ...previous, [item.id]: result.message }))
          return
        }
        const { width, height, fps, frameCount, durationSeconds, codec, mediaKind, sizeBytes } = result.value
        applyProbe(item.id, { width, height, fps, frameCount, durationSeconds, codec, mediaKind, sizeBytes: sizeBytes ?? null })
      })
    }
  }, [connection, mediaBin, errors])

  const addFiles = (paths: string[]) => {
    const { mediaBin: current, activeMedia } = stageStore.getState()
    const added: MediaBinItem[] = []
    for (const path of paths) {
      if ([...current, ...added].some((item) => samePath(item.path, path))) continue
      added.push({
        id: crypto.randomUUID(), path, name: extractBaseName(path) || path,
        mediaKind: isSupportedImagePath(path) ? 'image' : 'video',
        width: 0, height: 0, fps: null, frameCount: 0, durationSeconds: null, codec: null, thumbnailUrl: null, sizeBytes: null,
      })
    }
    if (added.length === 0) return 0
    stageStore.setState({ mediaBin: [...current, ...added] })
    if (!activeMedia) activateMedia(added[0])
    return added.length
  }

  const addPaths = (paths: string[], kind: 'file' | 'directory') => {
    void resolveMediaBinPaths(paths, kind).then(({ files, notice: nextNotice }) => {
      if (!mountedRef.current) return
      const addedCount = addFiles(files)
      const duplicateCount = files.length - addedCount
      const status = duplicateCount > 0 && kind === 'directory'
        ? `${nextNotice ?? ''} (${duplicateCount} already in bin.)`.trim()
        : nextNotice
      setNotice(status)
    })
  }

  const handlePicked = (result: PickerResult, kind: 'file' | 'directory') => {
    if (result.status === 'selected') addPaths(result.paths, kind)
    else if (result.status !== 'cancelled') setNotice(result.message ?? 'The picker could not be opened.')
  }

  const remove = (id: string) => {
    const remaining = stageStore.getState().mediaBin.filter((item) => item.id !== id)
    stageStore.setState({ mediaBin: remaining })
    if (activeId === id) activateMedia(remaining[0] ?? null)
    setErrors((previous) => {
      const next = { ...previous }
      delete next[id]
      return next
    })
  }

  const sources: DraftSourceItem[] = mediaBin.map((item) => ({ id: item.id, kind: 'file', path: item.path }))

  return (
    <aside className="op-media-bin" aria-label="Media Bin">
      <style>{BIN_STYLES}</style>
      <MediaDropzone
        variant="overview"
        sources={sources}
        onBrowseFiles={() => { void pickUpscaleFiles('Add videos or images').then((result) => handlePicked(result, 'file')) }}
        onBrowseFolder={() => { void pickUpscaleFolder('Add a batch folder').then((result) => handlePicked(result, 'directory')) }}
        onAddPaths={addPaths}
      />
      {notice ? <p className="op-media-note" role="status">{notice}</p> : null}
      <ul className="op-media-list">
        {mediaBin.map((item) => (
          <li key={item.id} className="op-media-item" data-active={item.id === activeId} title={item.path}>
            <button type="button" className="op-media-select" aria-pressed={item.id === activeId} onClick={() => { if (item.id !== activeId) activateMedia(item) }}>
              <span className="op-media-name">{item.name}</span>
              <span className="op-media-badges">{mediaBadges(item).map((badge) => <span key={badge}>{badge}</span>)}</span>
              {errors[item.id] ? <span className="op-media-note">Probe failed: {errors[item.id]}</span> : null}
            </button>
            <button type="button" className="op-media-remove" aria-label={`Remove ${item.name}`} onClick={() => remove(item.id)}>×</button>
          </li>
        ))}
      </ul>
    </aside>
  )
}

export default MediaBinSidebar
