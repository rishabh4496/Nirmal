import { useEffect, useState } from 'react'
import type { CoreConnection } from '../lib/coreClient'
import {
  fetchJobSpans,
  patchJobSpan,
  SpanClientError,
  type JobSpanManifest,
  type MosaicSpan,
} from '../lib/spansClient'

export interface MosaicSpanTrackProps {
  connection: CoreConnection
  jobId: string | null
  totalFrames: number
  currentFrame: number
  onSeekFrame?: (frameIndex: number) => void
  initialManifest?: JobSpanManifest | null
  onManifestChange?: (manifest: JobSpanManifest) => void
  fetchImpl?: typeof fetch
}

const SPAN_TRACK_CSS = `
.nrm-mosaic-span-panel {
  display: grid;
  gap: 8px;
  min-width: 0;
  color: var(--nrm-text-primary);
  font-family: var(--nrm-font-sans, 'Segoe UI Variable', 'Segoe UI', system-ui, sans-serif);
}
.nrm-span-track-heading {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  min-height: 20px;
  color: var(--nrm-text-muted);
  font-size: 12px;
}
.nrm-span-track-heading strong {
  color: var(--nrm-text-primary);
  font-size: 13px;
  font-weight: 600;
}
.nrm-span-track-revision {
  font-variant-numeric: tabular-nums;
}
.nrm-mosaic-span-panel .nrm-span-track {
  position: relative;
  height: 18px;
  overflow: hidden;
  border: 1px solid var(--nrm-border);
  border-radius: var(--nrm-radius-xs, 2px);
  background: var(--nrm-bg-matte, #101214);
}
.nrm-mosaic-span-panel .nrm-span-track.nrm-span-track-empty {
  display: flex;
  align-items: center;
  gap: 8px;
  height: auto;
  min-height: 26px;
  padding: 2px 10px;
  border-color: var(--nrm-border);
  background: var(--nrm-bg-raised, #1e222b);
  color: var(--nrm-text-muted);
  font-size: 12px;
  line-height: 1.4;
}
.nrm-mosaic-span-panel .nrm-span-track.nrm-span-track-empty > * {
  position: static;
  top: auto;
  bottom: auto;
  min-width: 0;
  border: 0;
  border-radius: 0;
  background: transparent;
  color: inherit;
  flex-shrink: 0;
}
.nrm-mosaic-span-panel .nrm-span-track.nrm-span-track-empty > span {
  flex: 1 1 auto;
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.nrm-span-marker {
  position: absolute;
  top: 2px;
  bottom: 2px;
  min-width: 2px;
  padding: 0;
  border: 0;
  border-radius: 1px;
  cursor: pointer;
  transition: opacity 100ms ease-out, outline-color 100ms ease-out;
}
.nrm-span-marker[data-kind='mosaic_ltx'] { background: var(--nrm-warning, #e6b45e); }
.nrm-span-marker[data-kind='prior_demosaic_rescue'] { background: var(--nrm-accent, #79bfff); }
.nrm-span-marker[data-kind='clean_passthrough'] { background: var(--nrm-success, #56c596); }
.nrm-span-marker[data-enabled='false'] { opacity: 0.45; }
.nrm-span-marker[aria-current='true'] { outline: 2px solid var(--nrm-text-primary); outline-offset: 1px; z-index: 1; }
.nrm-span-marker:focus-visible,
.nrm-span-seek:focus-visible,
.nrm-span-toggle:focus-visible {
  outline: 2px solid var(--nrm-accent);
  outline-offset: 2px;
}
.nrm-span-playhead {
  position: absolute;
  z-index: 2;
  top: 0;
  bottom: 0;
  width: 1px;
  background: var(--nrm-text-primary);
  pointer-events: none;
}
.nrm-span-list {
  display: grid;
  gap: 4px;
  max-height: 120px;
  margin: 0;
  padding: 0;
  overflow-y: auto;
  scrollbar-width: thin;
  list-style: none;
}
.nrm-span-row {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto;
  align-items: center;
  gap: 10px;
  min-height: 32px;
  padding: 4px 8px;
  border: 1px solid var(--nrm-border);
  border-radius: var(--nrm-radius-xs, 2px);
  background: var(--nrm-bg-panel);
}
.nrm-span-seek {
  display: grid;
  justify-items: start;
  gap: 2px;
  min-width: 0;
  padding: 2px 0;
  border: 0;
  background: transparent;
  color: var(--nrm-text-primary);
  text-align: left;
  cursor: pointer;
}
.nrm-span-seek-title {
  overflow: hidden;
  max-width: 100%;
  font-size: 12px;
  font-weight: 600;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.nrm-span-seek-meta {
  color: var(--nrm-text-muted);
  font-size: 11px;
  font-variant-numeric: tabular-nums;
}
.nrm-span-toggle {
  position: relative;
  width: 34px;
  height: 20px;
  padding: 0;
  border: 1px solid var(--nrm-border-strong);
  border-radius: var(--nrm-radius-pill, 9999px);
  background: var(--nrm-bg-raised);
  cursor: pointer;
}
.nrm-span-toggle[aria-checked='true'] {
  border-color: var(--nrm-accent);
  background: var(--nrm-accent);
}
.nrm-span-toggle:disabled { cursor: progress; opacity: 0.65; }
.nrm-span-toggle-knob {
  position: absolute;
  top: 2px;
  left: 2px;
  width: 14px;
  height: 14px;
  border-radius: 50%;
  background: var(--nrm-text-primary);
  transition: transform 100ms ease-out;
}
.nrm-span-toggle[aria-checked='true'] .nrm-span-toggle-knob {
  transform: translateX(14px);
  background: var(--nrm-on-accent, #101214);
}
.nrm-span-notice {
  margin: 0;
  color: var(--nrm-warning);
  font-size: 12px;
  line-height: 1.4;
}
@media (prefers-reduced-motion: reduce) {
  .nrm-mosaic-span-panel * { transition: none; }
}
html[data-nirmal-lite='on'] .nrm-mosaic-span-panel *,
html[data-nirmal-gpu-saver='active'] .nrm-mosaic-span-panel * {
  transition: none;
}
`

function clampPercent(value: number): number {
  return Math.min(100, Math.max(0, Number.isFinite(value) ? value : 0))
}

function spanKindLabel(span: MosaicSpan): string {
  switch (span.kind) {
    case 'clean_passthrough': return 'Clean passthrough'
    case 'mosaic_ltx': return 'Mosaic LTX'
    case 'prior_demosaic_rescue': return 'Prior-demosaic rescue'
  }
}

function confidenceLabel(span: MosaicSpan): string {
  return span.confidence === null ? 'Confidence unavailable' : `Confidence ${Math.round(span.confidence * 100)}%`
}

function spanStateLabel(span: MosaicSpan): string {
  return span.enabled ? 'Enabled' : 'Skipped'
}

function getErrorMessage(error: unknown): string {
  if (error instanceof SpanClientError) return error.message
  return 'The span request could not be completed.'
}

export function MosaicSpanTrack({
  connection,
  jobId,
  totalFrames,
  currentFrame,
  onSeekFrame,
  initialManifest,
  onManifestChange,
  fetchImpl,
}: MosaicSpanTrackProps) {
  const [manifest, setManifest] = useState<JobSpanManifest | null>(initialManifest ?? null)
  const [loading, setLoading] = useState(initialManifest === undefined && Boolean(connection.connected && jobId))
  const [pendingSpanId, setPendingSpanId] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [loadError, setLoadError] = useState<string | null>(null)

  useEffect(() => {
    let active = true
    if (initialManifest !== undefined) {
      setManifest(initialManifest)
      setLoading(false)
      setLoadError(null)
      return () => { active = false }
    }
    if (!jobId || !connection.connected) {
      setManifest(null)
      setLoading(false)
      setLoadError(null)
      return () => { active = false }
    }

    setManifest(null)
    setLoading(true)
    setLoadError(null)
    setNotice(null)
    void fetchJobSpans(connection, jobId, { fetchImpl })
      .then((nextManifest) => {
        if (!active) return
        setManifest(nextManifest)
        onManifestChange?.(nextManifest)
      })
      .catch((error: unknown) => {
        if (!active) return
        setLoadError(getErrorMessage(error))
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => { active = false }
  }, [connection.connected, connection.port, connection.sessionToken, fetchImpl, initialManifest, jobId, onManifestChange])

  const visibleManifest = jobId && manifest?.jobId === jobId ? manifest : null
  const spans = visibleManifest?.spans ?? []
  const frameCount = Number.isSafeInteger(totalFrames) && totalFrames > 0 ? totalFrames : 0
  const playheadPercent = frameCount > 0
    ? clampPercent((Math.min(frameCount - 1, Math.max(0, currentFrame)) / Math.max(1, frameCount - 1)) * 100)
    : 0

  const updateEnabled = async (span: MosaicSpan) => {
    if (!jobId || !visibleManifest || pendingSpanId) return
    setPendingSpanId(span.spanId)
    setNotice(null)
    try {
      const nextManifest = await patchJobSpan(connection, jobId, span.spanId, {
        expectedRevision: visibleManifest.revision,
        enabled: !span.enabled,
      }, { fetchImpl })
      setManifest(nextManifest)
      onManifestChange?.(nextManifest)
    } catch (error) {
      if (error instanceof SpanClientError && error.code === 'conflict') {
        setNotice('Core rejected the span update (HTTP 409). Refreshing the latest span manifest.')
        try {
          const latestManifest = await fetchJobSpans(connection, jobId, { fetchImpl })
          setManifest(latestManifest)
          onManifestChange?.(latestManifest)
          setNotice('The latest span manifest is loaded. Review the updated span state before trying again.')
        } catch {
          setNotice('The span manifest changed, but the latest version could not be loaded. Refresh the span list to continue.')
        }
      } else {
        setNotice(getErrorMessage(error))
      }
    } finally {
      setPendingSpanId(null)
    }
  }

  const empty = !jobId || (visibleManifest !== null && spans.length === 0) || initialManifest === null
  const offlineWithoutManifest = Boolean(jobId && !connection.connected && !visibleManifest && !loadError)
  const mismatchedManifest = Boolean(jobId && initialManifest && !visibleManifest)

  return (
    <section className="nrm-mosaic-span-panel" aria-label="Mosaic span timeline">
      <style>{SPAN_TRACK_CSS}</style>
      <div className="nrm-span-track-heading">
        <strong>Mosaic spans</strong>
        {visibleManifest ? (
          <span className="nrm-span-track-revision">Revision {visibleManifest.revision}</span>
        ) : null}
      </div>
      {empty ? (
        <div className="nrm-span-track nrm-span-track-empty" role="status">
          <svg width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true">
            <circle cx="6.75" cy="6.75" r="4.5" stroke="currentColor" strokeWidth="1.5" />
            <path d="m10.1 10.1 3.15 3.15" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
          </svg>
          <span>No detected mosaic spans yet — run a Scan job to inspect spans</span>
        </div>
      ) : loading ? (
        <div className="nrm-span-track nrm-span-track-empty" role="status">Loading mosaic spans…</div>
      ) : loadError ? (
        <div className="nrm-span-track nrm-span-track-empty" role="status">Span data unavailable: {loadError}</div>
      ) : offlineWithoutManifest ? (
        <div className="nrm-span-track nrm-span-track-empty" role="status">Connect to the desktop core to load mosaic spans.</div>
      ) : mismatchedManifest ? (
        <div className="nrm-span-track nrm-span-track-empty" role="status">Span manifest does not match the selected job.</div>
      ) : (
        <>
          <div className="nrm-span-track" role="group" aria-label="Detected mosaic span markers">
            {spans.map((span) => {
              const left = frameCount > 0 ? clampPercent((span.startFrame / frameCount) * 100) : 0
              const right = frameCount > 0 ? clampPercent(((span.endFrame + 1) / frameCount) * 100) : 0
              const width = Math.max(0, right - left)
              const selected = span.startFrame <= currentFrame && currentFrame <= span.endFrame
              const markerLabel = `${spanKindLabel(span)}, frames ${span.startFrame}–${span.endFrame}, ${confidenceLabel(span)}, ${spanStateLabel(span)}`
              return (
                <button
                  key={span.spanId}
                  type="button"
                  className="nrm-span-marker"
                  data-kind={span.kind}
                  data-enabled={span.enabled}
                  aria-label={markerLabel}
                  aria-current={selected ? 'true' : undefined}
                  style={{ left: `${left}%`, width: `${width}%` }}
                  onClick={() => onSeekFrame?.(span.startFrame)}
                />
              )
            })}
            <span className="nrm-span-playhead" style={{ left: `${playheadPercent}%` }} aria-hidden="true" />
          </div>
          <ul className="nrm-span-list" aria-label="Detected mosaic span list">
            {spans.map((span) => (
              <li className="nrm-span-row" key={span.spanId}>
                <button
                  type="button"
                  className="nrm-span-seek"
                  aria-label={`Seek to frame ${span.startFrame}: ${spanKindLabel(span)}, frames ${span.startFrame}–${span.endFrame}, ${confidenceLabel(span)}, ${spanStateLabel(span)}`}
                  onClick={() => onSeekFrame?.(span.startFrame)}
                >
                  <span className="nrm-span-seek-title">{spanKindLabel(span)} · {spanStateLabel(span)}</span>
                  <span className="nrm-span-seek-meta">
                    Frames {span.startFrame}–{span.endFrame} · {confidenceLabel(span)}
                  </span>
                </button>
                <button
                  type="button"
                  role="switch"
                  className="nrm-span-toggle"
                  aria-label={`${span.enabled ? 'Skip' : 'Enable'} ${spanKindLabel(span)} span, frames ${span.startFrame}–${span.endFrame}`}
                  aria-checked={span.enabled}
                  disabled={pendingSpanId !== null}
                  onClick={() => { void updateEnabled(span) }}
                >
                  <span className="nrm-span-toggle-knob" aria-hidden="true" />
                </button>
              </li>
            ))}
          </ul>
        </>
      )}
      {notice ? <p className="nrm-span-notice" role="status">{notice}</p> : null}
    </section>
  )
}
