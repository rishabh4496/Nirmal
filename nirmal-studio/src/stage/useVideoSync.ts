/** Two-way sync between the <video> element and the transient timeline store. */
import { useEffect } from 'react'
import { timelineStore } from '../stores/index.ts'
import { stageNoticeStore } from './diagnostics.ts'

/**
 * Number of frames the timeline can address. The probed frame count wins; browser-picked files
 * have none until the element reports a duration, so the duration stands in for it.
 */
export function resolveFrameBound(totalFrames: number, duration: number, fps: number): number | null {
  if (totalFrames > 0) return totalFrames
  if (Number.isFinite(duration) && duration > 0) return Math.max(1, Math.round(duration * fps))
  return null
}

/**
 * Microsecond tolerance that matches `timelineStore.seekTime`. A time that lands a hair under a frame
 * boundary (for example 23.999999 at 24 fps) belongs to that frame, not the one before it.
 */
const FRAME_EPSILON = 1e-6

/** Frame index shown at `seconds`, clamped to the bound when one is known. */
export function frameAtTime(seconds: number, fps: number, bound: number | null): number {
  const raw = Math.max(0, Math.floor(seconds * fps + FRAME_EPSILON))
  return bound === null ? raw : Math.min(bound - 1, raw)
}

/** The out point is inclusive: playback stops once the whole out frame has been shown. */
export function shouldPauseAtTrimOut(exactFrame: number, trimInFrame: number, trimOutFrame: number): boolean {
  return trimOutFrame > trimInFrame && exactFrame >= trimOutFrame + 1
}

function isAbortError(error: unknown): boolean {
  return typeof error === 'object' && error !== null && (error as { name?: unknown }).name === 'AbortError'
}

function describePlaybackError(error: unknown): string {
  const message = error instanceof Error ? error.message : typeof error === 'string' ? error : ''
  return message ? `Playback failed: ${message}` : 'Playback failed: the browser could not decode this media.'
}

export function useVideoSync(video: HTMLVideoElement | null): void {
  useEffect(() => {
    if (!video) return
    let raf = 0
    // Every start/stop bumps the generation. A play() promise from an earlier generation is stale.
    let gen = 0
    let lastWritten = timelineStore.getState().currentFrame
    // Remembered so a file shorter than its probed frame count cannot cause a seek loop.
    let requested = -1
    // A seek that arrived before the element could take it. Replayed on loadedmetadata and seeked.
    let pendingSeek: number | null = null

    const ready = () => video.readyState >= 1 && !video.seeking
    const cancelFrame = () => {
      if (raf) cancelAnimationFrame(raf)
      raf = 0
    }

    const applyPlaybackPrefs = () => {
      const { muted, volume, playbackRate } = timelineStore.getState()
      if (video.muted !== muted) video.muted = muted
      if (video.volume !== volume) video.volume = volume
      if (video.playbackRate !== playbackRate) video.playbackRate = playbackRate
    }

    const seek = (frame: number) => {
      const { fps } = timelineStore.getState()
      if (!ready()) {
        pendingSeek = frame
        return
      }
      pendingSeek = null
      lastWritten = frame
      // Aim at the middle of the frame so rounding never lands on its neighbour.
      requested = frame
      video.currentTime = (frame + 0.5) / fps
    }

    // Runs on loadedmetadata and seeked. The deferred frame is the latest one asked for, because any
    // later seek overwrites it, so it is the frame that must land.
    const flushPendingSeek = () => {
      const { currentFrame, isPlaying } = timelineStore.getState()
      const wanted = pendingSeek ?? currentFrame
      pendingSeek = null
      if (!isPlaying && wanted !== requested) seek(wanted)
    }

    const tick = () => {
      raf = 0
      const state = timelineStore.getState()
      if (!state.isPlaying) return
      const { fps, trimInFrame, trimOutFrame, totalFrames } = state
      const trimmed = trimOutFrame > trimInFrame
      const exact = video.currentTime * fps + FRAME_EPSILON
      // Playback that drifted before the in point (for example after a scrub) is pulled back into range.
      if (trimmed && exact < trimInFrame) {
        seek(trimInFrame)
        timelineStore.setState({ currentFrame: trimInFrame, currentTimeSeconds: trimInFrame / fps })
        raf = requestAnimationFrame(tick)
        return
      }
      const bound = resolveFrameBound(totalFrames, video.duration, fps)
      const frame = frameAtTime(video.currentTime, fps, bound)
      const pauseAtOut = shouldPauseAtTrimOut(exact, trimInFrame, trimOutFrame)
      const shown = pauseAtOut ? trimOutFrame : frame
      if (shown !== lastWritten) {
        lastWritten = shown
        timelineStore.setState({ currentFrame: shown, currentTimeSeconds: video.currentTime })
      }
      if (pauseAtOut) {
        timelineStore.setState({ isPlaying: false })
        return
      }
      raf = requestAnimationFrame(tick)
    }

    const start = () => {
      const generation = ++gen
      cancelFrame()
      applyPlaybackPrefs()
      const fail = (error: unknown) => {
        if (generation !== gen) return
        timelineStore.setState({ isPlaying: false })
        // A superseded or interrupted play request is normal; only genuine rejections are reported.
        if (!isAbortError(error)) stageNoticeStore.setState({ mediaError: describePlaybackError(error) })
      }
      let pending: Promise<void>
      try {
        pending = Promise.resolve(video.play())
      } catch (error) {
        fail(error)
        return
      }
      pending.then(
        () => {
          if (generation === gen) raf = requestAnimationFrame(tick)
        },
        fail,
      )
    }

    const stop = () => {
      gen += 1
      cancelFrame()
      video.pause()
    }

    const onEnded = () => {
      const { fps, totalFrames } = timelineStore.getState()
      const bound = resolveFrameBound(totalFrames, video.duration, fps)
      const finalFrame = bound === null ? lastWritten : bound - 1
      // Mark the final frame as written first, so the subscription does not seek back to it.
      lastWritten = finalFrame
      timelineStore.setState({
        currentFrame: finalFrame,
        currentTimeSeconds: Number.isFinite(video.duration) ? video.duration : finalFrame / fps,
        isPlaying: false,
      })
    }

    const onSeeked = () => {
      flushPendingSeek()
    }

    const onLoaded = () => {
      applyPlaybackPrefs()
      seek(timelineStore.getState().currentFrame)
      if (timelineStore.getState().isPlaying) start()
    }

    const unsubscribe = timelineStore.subscribe((state, prev) => {
      if (state.muted !== prev.muted || state.volume !== prev.volume || state.playbackRate !== prev.playbackRate) {
        applyPlaybackPrefs()
      }
      if (state.isPlaying !== prev.isPlaying) {
        if (state.isPlaying) start()
        else stop()
      }
      if (state.currentFrame !== lastWritten) seek(state.currentFrame)
    })
    video.addEventListener('seeked', onSeeked)
    video.addEventListener('ended', onEnded)
    video.addEventListener('loadedmetadata', onLoaded)
    if (video.readyState >= 1) onLoaded()

    return () => {
      unsubscribe()
      gen += 1
      cancelFrame()
      video.removeEventListener('seeked', onSeeked)
      video.removeEventListener('ended', onEnded)
      video.removeEventListener('loadedmetadata', onLoaded)
    }
  }, [video])
}
