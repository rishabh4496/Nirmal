/** Resolves a displayable source URL for the active video or still image. */
import { useCallback, useEffect, useState } from 'react'
import { convertFileSrc, isTauri } from '@tauri-apps/api/core'
import type { CoreConnection } from '../lib/coreClient.ts'
import { renderPreviewFrame, requestPlayableMediaStream } from '../lib/previewClient.ts'
import type { MediaBinItem } from '../contracts/opticalStudioContract.ts'
import { stageNoticeStore } from './diagnostics.ts'

const PREPARE_POLL_MS = 1500
const MAX_PREPARE_POLLS = 400

export interface MediaSource {
  url: string | null
  loading: boolean
  /** Call when the element cannot decode `url`. */
  onElementError: () => void
}

export function useMediaSource(connection: CoreConnection, media: MediaBinItem | null): MediaSource {
  const [resolved, setResolved] = useState<{ id: string | null; url: string } | null>(null)
  const [loading, setLoading] = useState(false)
  // The retry count belongs to one media item. Storing the item id with it means a new item always
  // starts at zero, even in the render before any reset effect could run.
  const [attemptState, setAttemptState] = useState<{ id: string | null; count: number }>({ id: null, count: 0 })
  const id = media?.id ?? null
  const path = media?.path ?? null
  const kind = media?.mediaKind ?? null
  const attempt = attemptState.id === id ? attemptState.count : 0
  const { connected, port, sessionToken } = connection

  useEffect(() => {
    setResolved(null)
    stageNoticeStore.setState({ transcodeNotice: null, mediaError: null })
    if (!path) return
    const controller = new AbortController()
    let timer = 0
    let polls = 0
    const done = (next: string | null, error: string | null = null) => {
      if (controller.signal.aborted) return
      setResolved(next ? { id, url: next } : null)
      setLoading(false)
      // A usable URL means the source can be shown, so an earlier failure no longer applies.
      if (next) stageNoticeStore.setState({ mediaError: null })
      if (error) stageNoticeStore.setState({ mediaError: error })
    }
    setLoading(true)

    if (path.startsWith('data:') || path.startsWith('blob:')) {
      done(path)
      return () => controller.abort()
    }
    if (media?.thumbnailUrl && (media.thumbnailUrl.startsWith('data:') || media.thumbnailUrl.startsWith('blob:'))) {
      done(media.thumbnailUrl)
      return () => controller.abort()
    }

    const loadImage = async () => {
      if (attempt === 0 && isTauri()) return done(convertFileSrc(path))
      // Browser preview or an undecodable format (for example TIFF): ask the core to decode it.
      const result = await renderPreviewFrame(connection, {
        path,
        frameIndex: 0,
        render: false,
        demosaic: { enabled: false, modelId: 'kiyo-v4', rescueMode: 'auto_guided', sensitivity: 'normal', quantization: 'auto' },
        upscale: { enabled: false, modelId: 'fast.span', family: 'fast', preset: 'fast', scaleFactor: 2 },
      }, { signal: controller.signal })
      if (result.ok) done(result.value.originalDataUrl)
      else done(null, result.message)
    }

    const loadVideo = async () => {
      const result = await requestPlayableMediaStream(connection, path, {
        signal: controller.signal,
        retry: attempt > 0 && polls === 0,
      })
      if (controller.signal.aborted) return
      if (!result.ok) {
        // The desktop shell can still play common containers straight from disk. That fallback is a
        // working source, so the core's error is not shown once it succeeds.
        if (isTauri() && attempt === 0) return done(convertFileSrc(path))
        return done(null, result.message)
      }
      const stream = result.value
      if (stream.status === 'preparing' || stream.mode === 'preparing') {
        polls += 1
        if (polls > MAX_PREPARE_POLLS) return done(null, 'Preparing the playback proxy took too long.')
        timer = window.setTimeout(() => void loadVideo(), PREPARE_POLL_MS)
        return
      }
      if (stream.status === 'error') return done(null, stream.message ?? 'The core could not prepare playback.')
      if (stream.transcoded) {
        stageNoticeStore.setState({
          transcodeNotice: stream.message ?? 'The original codec is not playable in the viewer.',
        })
      }
      done(stream.streamUrl)
    }

    void (kind === 'image' ? loadImage() : loadVideo())
    return () => {
      controller.abort()
      window.clearTimeout(timer)
    }
    // `connection` is reduced to its identifying fields so a new object does not reload media.
  }, [id, path, kind, connected, port, sessionToken, attempt])

  const onElementError = useCallback(() => {
    if (attempt === 0) setAttemptState({ id, count: 1 })
    else stageNoticeStore.setState({ mediaError: 'This file cannot be decoded for display.' })
  }, [attempt, id])

  // Never hand the previous item's URL to the new item's element during the switching render.
  const url = resolved && resolved.id === id ? resolved.url : null
  return { url, loading, onElementError }
}
