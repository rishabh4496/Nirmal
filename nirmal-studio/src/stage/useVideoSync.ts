/** Two-way sync between the <video> element and the transient timeline store. */
import { useEffect } from 'react'
import { timelineStore } from '../stores'

export function useVideoSync(video: HTMLVideoElement | null): void {
  useEffect(() => {
    if (!video) return
    let raf = 0
    let lastWritten = timelineStore.getState().currentFrame
    // Remembered so a file shorter than its probed frame count cannot cause a seek loop.
    let requested = -1

    const seek = (frame: number) => {
      const { fps } = timelineStore.getState()
      lastWritten = frame
      // Aim at the middle of the frame so rounding never lands on its neighbour.
      if (video.readyState < 1 || video.seeking) return
      requested = frame
      video.currentTime = (frame + 0.5) / fps
    }
    const catchUp = () => {
      const { currentFrame, isPlaying } = timelineStore.getState()
      if (!isPlaying && currentFrame !== requested) seek(currentFrame)
    }
    const tick = () => {
      const { fps, isPlaying, trimInFrame, trimOutFrame, totalFrames } = timelineStore.getState()
      if (!isPlaying) return
      const frame = Math.min(Math.max(0, totalFrames - 1), Math.floor(video.currentTime * fps))
      if (frame !== lastWritten) {
        lastWritten = frame
        timelineStore.setState({ currentFrame: frame, currentTimeSeconds: video.currentTime })
      }
      if (trimOutFrame > trimInFrame && frame >= trimOutFrame) {
        timelineStore.setState({ isPlaying: false })
        return
      }
      raf = requestAnimationFrame(tick)
    }
    const start = () => {
      cancelAnimationFrame(raf)
      video.play().then(
        () => { raf = requestAnimationFrame(tick) },
        () => timelineStore.setState({ isPlaying: false }),
      )
    }
    const stop = () => {
      cancelAnimationFrame(raf)
      video.pause()
    }
    const onEnded = () => timelineStore.setState({ isPlaying: false })
    const onLoaded = () => {
      seek(timelineStore.getState().currentFrame)
      if (timelineStore.getState().isPlaying) start()
    }

    const unsubscribe = timelineStore.subscribe((state, prev) => {
      if (state.isPlaying !== prev.isPlaying) {
        if (state.isPlaying) start()
        else stop()
      }
      if (state.currentFrame !== lastWritten) seek(state.currentFrame)
    })
    video.addEventListener('seeked', catchUp)
    video.addEventListener('ended', onEnded)
    video.addEventListener('loadedmetadata', onLoaded)
    if (video.readyState >= 1) onLoaded()

    return () => {
      unsubscribe()
      cancelAnimationFrame(raf)
      video.removeEventListener('seeked', catchUp)
      video.removeEventListener('ended', onEnded)
      video.removeEventListener('loadedmetadata', onLoaded)
    }
  }, [video])
}
