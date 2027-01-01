import { useEffect, useRef, useState } from 'react'
import { MediaDropzone, extractBaseName, isLikelyImagePath, isLikelyMediaPath } from '../components/MediaDropzone'
import type { DraftSourceItem } from '../components/upscale/types'
import type { MediaBinItem } from '../contracts/opticalStudioContract'
import type { CoreConnection } from '../lib/coreClient'
import { probeMediaPreview } from '../lib/previewClient'
import { pickUpscaleFiles, pickUpscaleFolder, type PickerResult } from '../lib/upscalePicker'
import { stageStore, useStageStore } from '../stores/stageStore'
import { timelineStore } from '../stores/timelineStore'

export interface MediaBinSidebarProps {
  connection: CoreConnection
}

const samePath = (a: string, b: string) => a.replace(/\//g, '\\').toLowerCase() === b.replace(/\//g, '\\').toLowerCase()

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

  // Probes anything still unmeasured, including files added before the core came up.
  useEffect(() => {
    if (!connection.connected) return
    for (const item of mediaBin) {
      if (item.width > 0 || errors[item.id] || probing.current.has(item.id)) continue
      probing.current.add(item.id)
      void probeMediaPreview(connection, item.path).then((result) => {
        probing.current.delete(item.id)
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
        mediaKind: isLikelyImagePath(path) ? 'image' : 'video',
        width: 0, height: 0, fps: null, frameCount: 0, durationSeconds: null, codec: null, thumbnailUrl: null, sizeBytes: null,
      })
    }
    if (added.length === 0) return
    stageStore.setState({ mediaBin: [...current, ...added] })
    if (!activeMedia) activateMedia(added[0])
  }

  const addPaths = (paths: string[], kind: 'file' | 'directory') => {
    const files = kind === 'file' ? paths.filter(isLikelyMediaPath) : []
    addFiles(files)
    // Explorer drops report folders as files, so anything without a media extension lands here too.
    const skipped = paths.filter((path) => !files.includes(path)).map((path) => extractBaseName(path) || path)
    setNotice(skipped.length > 0 ? `Not added: ${skipped.join(', ')}. Folder batches are not supported yet; add the video or image files themselves.` : null)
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
