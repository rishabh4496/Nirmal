/**
 * Loads the core's span manifest for the job matching the active media and persists
 * include/exclude toggles. Without a known job the toggle stays local to the timeline store.
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import type { CoreConnection } from '../lib/coreClient.ts'
import { fetchJobSpans, patchJobSpan, SpanClientError, type SpanManifestResult } from '../lib/spansClient.ts'
import { timelineStore, useQueueStore, useTelemetryStore } from '../stores/index.ts'
import type { SpanHeatmapEntry } from '../contracts/opticalStudioContract.ts'
import { samePath } from './transport.ts'

const BADGES: Partial<Record<string, string>> = {
  flagged: 'Needs review',
  failed: 'Failed',
  retry_pending: 'Retry pending',
}

type SpanKind = SpanHeatmapEntry['kind']
const SPAN_UI_KINDS: ReadonlySet<string> = new Set<SpanKind>(['mosaic', 'blur', 'face_mosaic', 'manual'])

/**
 * Keeps the kind the core reports when the timeline can show it. Core kinds that have no timeline
 * colour (for example `mosaic_ltx`) fall back to the mosaic shading.
 */
export function toSpanKind(kind: string): SpanKind {
  return SPAN_UI_KINDS.has(kind) ? (kind as SpanKind) : 'mosaic'
}

export function toSpanEntries(manifest: SpanManifestResult): SpanHeatmapEntry[] {
  return manifest.spans
    .filter((span) => span.kind !== 'clean_passthrough')
    .map((span) => ({
      spanId: span.spanId,
      startFrame: span.startFrame,
      endFrame: span.endFrame,
      kind: toSpanKind(span.kind),
      // The core reports null when it has no score; that is not a low score.
      confidence: span.confidence ?? 1,
      included: span.enabled,
      reviewBadge: BADGES[span.state] ?? null,
    }))
}

/**
 * Runs tasks one after another, in submission order. Each task starts only after the previous one
 * has settled, so two quick toggles never send two PATCHes against the same manifest revision.
 */
export function createSerialRunner(): <T>(task: () => Promise<T>) => Promise<T> {
  let tail: Promise<unknown> = Promise.resolve()
  return <T>(task: () => Promise<T>): Promise<T> => {
    const run = tail.then(task)
    tail = run.then(() => undefined, () => undefined)
    return run
  }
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
  // Bumped whenever the job changes, so a PATCH started for the previous clip cannot write back.
  const generation = useRef(0)
  const serial = useRef<ReturnType<typeof createSerialRunner> | null>(null)
  serial.current ??= createSerialRunner()
  const [notice, setNotice] = useState<string | null>(null)

  const adopt = useCallback((next: SpanManifestResult) => {
    manifest.current = next
    timelineStore.setState({ spans: toSpanEntries(next) })
  }, [])

  useEffect(() => {
    generation.current += 1
  }, [jobId])

  // Only a new clip clears the manifest. A job-state change refetches it in place, so a toggle in flight keeps its revision.
  useEffect(() => {
    manifest.current = null
    setNotice(null)
  }, [jobId])

  useEffect(() => {
    if (!jobId || !connection.connected) return
    let active = true
    fetchJobSpans(connection, jobId).then(
      (next) => { if (active) adopt(next) },
      (error: unknown) => {
        if (!active) return
        // A job with no span manifest yet (for example a v2 batch item before its spans exist) has no spans, not a fault.
        if (error instanceof SpanClientError && error.status === 404) {
          adopt({ jobId, revision: 0, spans: [] })
          return
        }
        setNotice(error instanceof Error ? error.message : 'The span manifest is unavailable.')
      },
    )
    return () => { active = false }
  }, [jobId, jobState, connection.connected, connection.port, connection.sessionToken, adopt])

  const toggle = useCallback((span: SpanHeatmapEntry): Promise<void> => {
    const included = !span.included
    const owner = generation.current
    setIncluded(span.spanId, included)
    setNotice(null)
    return serial.current!(async () => {
      // The clip changed while this toggle waited in line. Its span belongs to the old clip.
      if (owner !== generation.current) return
      const current = manifest.current
      if (!current || !current.spans.some((s) => s.spanId === span.spanId)) return
      try {
        const next = await patchJobSpan(connection, current.jobId, span.spanId, {
          expectedRevision: current.revision,
          enabled: included,
        })
        if (owner === generation.current) adopt(next)
      } catch (error) {
        if (owner !== generation.current) return
        setIncluded(span.spanId, span.included)
        setNotice(error instanceof Error ? error.message : 'The span could not be updated.')
        if (error instanceof SpanClientError && error.code === 'conflict') {
          fetchJobSpans(connection, current.jobId).then(
            (fresh) => { if (owner === generation.current) adopt(fresh) },
            () => undefined,
          )
        }
      }
    })
  }, [connection, adopt])

  return { toggle, notice }
}
