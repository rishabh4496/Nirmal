/**
 * Loads the core's span manifest for the job matching the active media and persists
 * include/exclude toggles. Without a known job the toggle stays local to the timeline store.
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import type { CoreConnection } from '../lib/coreClient'
import { fetchJobSpans, patchJobSpan, SpanClientError, type SpanManifestResult } from '../lib/spansClient'
import { timelineStore, useQueueStore, useTelemetryStore } from '../stores'
import type { SpanHeatmapEntry } from '../contracts/opticalStudioContract'
import { samePath } from './transport'

const BADGES: Partial<Record<string, string>> = {
  flagged: 'Needs review',
  failed: 'Failed',
  retry_pending: 'Retry pending',
}

function toEntries(manifest: SpanManifestResult): SpanHeatmapEntry[] {
  return manifest.spans
    .filter((span) => span.kind !== 'clean_passthrough')
    .map((span) => ({
      spanId: span.spanId,
      startFrame: span.startFrame,
      endFrame: span.endFrame,
      kind: 'mosaic',
      // The core reports null when it has no score; that is not a low score.
      confidence: span.confidence ?? 1,
      included: span.enabled,
      reviewBadge: BADGES[span.state] ?? null,
    }))
}

const setIncluded = (spanId: string, included: boolean) => {
  timelineStore.setState((state) => ({
    spans: state.spans.map((s) => (s.spanId === spanId ? { ...s, included } : s)),
  }))
}

export function useSpanManifest(connection: CoreConnection, mediaPath: string | null) {
  const jobId = useQueueStore((state) => {
    if (!mediaPath) return null
    for (let i = state.batches.length - 1; i >= 0; i -= 1) {
      const item = state.batches[i].items.find((entry) => entry.job_id && samePath(entry.input, mediaPath))
      if (item) return item.job_id
    }
    return null
  })
  const jobState = useTelemetryStore((s) => s.jobState)
  const manifest = useRef<SpanManifestResult | null>(null)
  const [notice, setNotice] = useState<string | null>(null)

  const adopt = useCallback((next: SpanManifestResult) => {
    manifest.current = next
    timelineStore.setState({ spans: toEntries(next) })
  }, [])

  useEffect(() => {
    manifest.current = null
    setNotice(null)
    if (!jobId || !connection.connected) return
    let active = true
    fetchJobSpans(connection, jobId).then(
      (next) => { if (active) adopt(next) },
      (error: unknown) => {
        if (active) setNotice(error instanceof Error ? error.message : 'The span manifest is unavailable.')
      },
    )
    return () => { active = false }
  }, [jobId, jobState, connection.connected, connection.port, connection.sessionToken, adopt])

  const toggle = useCallback(async (span: SpanHeatmapEntry) => {
    const included = !span.included
    setIncluded(span.spanId, included)
    setNotice(null)
    const current = manifest.current
    if (!current || !current.spans.some((s) => s.spanId === span.spanId)) return
    try {
      adopt(await patchJobSpan(connection, current.jobId, span.spanId, {
        expectedRevision: current.revision,
        enabled: included,
      }))
    } catch (error) {
      setIncluded(span.spanId, span.included)
      setNotice(error instanceof Error ? error.message : 'The span could not be updated.')
      if (error instanceof SpanClientError && error.code === 'conflict') {
        fetchJobSpans(connection, current.jobId).then(adopt, () => undefined)
      }
    }
  }, [connection, adopt])

  return { toggle, notice }
}
