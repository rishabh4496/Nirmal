import { MotionConfig, motion } from 'framer-motion'
import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  BatchQueuePanel,
  MODE_DISPLAY_LABELS,
  OutputPreflightPanel,
  PresetModePanel,
  createDefaultOutputSettings,
  createDefaultUpscaleSettings,
  type ApiV2Error,
  type BackendAvailability,
  type BatchItemState,
  type BatchSettingsSnapshotView,
  type BatchSummaryView,
  type DraftBatchView,
  type DraftSourceItem,
  type ModelDescriptorView,
  type OutputSettings,
  type PreflightCheck,
  type SourceEntry,
  type UpscaleMode,
  type UpscaleProgressSnapshot,
  type UpscaleSettings,
} from './components/upscale'
import {
  loadCoreSession,
  loadShellStatus,
  retryCoreConnection,
  type CoreSessionCredentials,
  type ShellStatus,
} from './lib/shell'
import {
  PROTOCOL_VERSION_V2,
  applyWsV2EventToBatches,
  createUpscaleApiV2Client,
  freezeCreateBatchRequest,
  isValidLocalAbsolutePath,
  validateCreateBatchRequest,
  validateCreateJobRequest,
  validateSegmentationSettings,
  type BatchCreateResponse,
  type BatchSnapshot,
  type CreateBatchRequest,
  type JobSnapshotV2,
  type PartManifest,
  type PartialOutputInfo,
  type WsV2Envelope,
} from './lib/upscaleApiV2'
import {
  inspectUpscaleSourcePath,
  openLocalOutputPath,
  pickOutputDirectory,
  pickUpscaleFiles,
  pickUpscaleFolder,
  type SourcePathInspection,
} from './lib/upscalePicker'

const StudioEmblem = lazy(() => import('./components/StudioEmblem'))

type WorkspaceView = 'upscaler' | 'status'

const initialStatus: ShellStatus = {
  appName: 'Nirmal Studio',
  appVersion: '0.1.0',
  stage: 'Stage 1',
  protocolVersion: 2,
  coreRuntimePresent: false,
  coreProcessConnected: false,
  processingWorkersReady: false,
  sessionId: null,
  baseUrl: null,
  port: null,
  statusMessage: 'Reading desktop shell status…',
}

const initialCoreSession: CoreSessionCredentials = {
  connected: false,
  baseUrl: null,
  token: null,
  protocolVersion: null,
  sessionId: null,
  port: null,
  statusMessage: 'Reading local core session…',
}

function StatusValue({ ready, children }: { ready: boolean; children: string }) {
  return (
    <span className="status-value">
      <span className={`status-dot${ready ? ' status-dot-ready' : ''}`} aria-hidden="true" />
      {children}
    </span>
  )
}

function normalizeSourceKey(kind: SourceEntry['kind'], path: string): string {
  return `${kind}:${path.trim().toLowerCase()}`
}

function mapInspectionToLocalCheck(
  inspection: SourcePathInspection,
  expectedKind: SourceEntry['kind'],
): NonNullable<DraftSourceItem['localCheck']> {
  if (!inspection.is_absolute) {
    return { status: 'invalid', message: inspection.note }
  }
  if (inspection.is_reparse_point) {
    return { status: 'reparse_blocked', message: inspection.note }
  }
  if (!inspection.exists || inspection.kind === 'missing') {
    return { status: 'missing', message: inspection.note }
  }
  if (inspection.kind === 'invalid') {
    return { status: 'invalid', message: inspection.note }
  }
  if (inspection.kind !== expectedKind) {
    return {
      status: 'invalid',
      message: `Expected ${expectedKind} but found ${inspection.kind}. ${inspection.note}`,
    }
  }
  return { status: 'exists', message: inspection.note }
}

function sanitizePartsForView(parts: PartManifest[] | undefined) {
  if (!Array.isArray(parts)) return undefined
  return parts.map((part) => {
    const isReady = part.state === 'ready' || part.state === 'partial_ready'
    return {
      part_id: part.part_id,
      part_index: part.part_index,
      start_frame: part.start_frame,
      end_frame: part.end_frame,
      first_pts: part.first_pts ?? null,
      last_pts: part.last_pts ?? null,
      time_base: part.time_base ?? null,
      state: part.state,
      output_path: isReady ? part.output_path ?? null : null,
      content_hash: part.content_hash ?? null,
      frame_count: part.frame_count ?? null,
      current_frame: part.current_frame ?? null,
      progress_percent: part.progress_percent ?? null,
      verification: part.verification ?? null,
      error: part.error ?? null,
    }
  })
}

function sanitizePartialOutputForView(partial: PartialOutputInfo | null | undefined) {
  if (!partial) return null
  return {
    output_path: partial.output_path ?? null,
    included_part_ids: Array.isArray(partial.included_part_ids)
      ? [...partial.included_part_ids]
      : [],
    start_frame: partial.start_frame ?? null,
    end_frame: partial.end_frame ?? null,
    first_pts: partial.first_pts ?? null,
    last_pts: partial.last_pts ?? null,
    time_base: partial.time_base ?? null,
    frame_count: partial.frame_count ?? null,
    verification: partial.verification ?? null,
    assembly_error: partial.assembly_error ?? null,
  }
}

function buildBatchSettingsSnapshotView(
  mode: UpscaleMode,
  upscale: UpscaleSettings | null,
  output: OutputSettings,
  profileId: string | null = null,
): BatchSettingsSnapshotView {
  const scaleText =
    upscale === null
      ? null
      : upscale.scale.kind === 'factor'
        ? `${upscale.scale.value}x`
        : `${upscale.scale.width}x${upscale.scale.height}`
  const segSummary =
    upscale === null
      ? 'seg=backend-default(>300s/300s/±30s/keep)'
      : `seg=${String(upscale.segmentation.enabled)}/${upscale.segmentation.target_part_duration_seconds}s/±${upscale.segmentation.hard_cut_snap_tolerance_seconds}s/keep=${String(upscale.segmentation.keep_parts)}`

  return Object.freeze({
    mode,
    upscale_family: upscale?.family ?? null,
    upscale_model_id: upscale?.model_id ?? null,
    upscale_scale: scaleText,
    segmentation_summary: segSummary,
    output_root: output.output_root,
    container: output.container,
    codec: output.codec,
    overwrite: output.overwrite,
    color_policy: output.color_policy,
    restoration_profile_id: profileId,
  })
}

function toBatchSummary(
  resp: BatchCreateResponse | BatchSnapshot,
  lastEventCursor: number | null = null,
  fallbackSnapshot: BatchSettingsSnapshotView | null = null,
): BatchSummaryView {
  const mode = fallbackSnapshot?.mode ?? ('settings' in resp && resp.settings ? resp.settings.mode : null)
  return {
    batch_id: resp.batch_id,
    state: resp.state,
    accepted_count: resp.accepted_count,
    rejected_count: resp.rejected_count,
    settings_revision: 'settings_revision' in resp ? resp.settings_revision : null,
    last_event_cursor: lastEventCursor,
    mode,
    settings_snapshot: fallbackSnapshot,
    items: resp.items.map((item) => ({
      input: item.input,
      job_id: item.job_id,
      state: item.state as BatchItemState,
      error: item.error
        ? {
            code: item.error.code,
            message: item.error.message,
            retryable: item.error.retryable,
            details: item.error.details,
          }
        : null,
      output_path: item.output_path ?? null,
      parts: sanitizePartsForView(item.parts),
      ready_part_paths: item.ready_part_paths,
      partial_output_path: item.partial_output_path ?? null,
      partial_output: sanitizePartialOutputForView(item.partial_output),
      resume_eligible: item.resume_eligible ?? null,
      completed_percent: item.completed_percent ?? null,
      last_committed_frame: item.last_committed_frame ?? null,
      last_committed_pts: item.last_committed_pts ?? null,
      assembly_error: item.assembly_error ?? null,
      draining: item.draining ?? null,
    })),
  }
}

function toSingleJobBatchSummary(
  job: JobSnapshotV2,
  inputPath: string,
  snapshot: BatchSettingsSnapshotView,
): BatchSummaryView {
  const errObj =
    job.error && typeof job.error === 'object' && 'code' in job.error && 'message' in job.error
      ? ({
          code: String(job.error.code),
          message: String(job.error.message),
          retryable: Boolean((job.error as { retryable?: unknown }).retryable),
        } satisfies ApiV2Error)
      : null

  return {
    batch_id: job.batch_id ?? `single-${job.job_id}`,
    state: job.state,
    accepted_count: 1,
    rejected_count: 0,
    last_event_cursor: Number.isInteger(job.event_cursor) ? job.event_cursor : null,
    mode: snapshot.mode,
    settings_snapshot: snapshot,
    items: [
      {
        input: inputPath,
        job_id: job.job_id,
        state: job.state as BatchItemState,
        stage: job.stage,
        output_path: job.output_path ?? null,
        error: errObj,
        parts: sanitizePartsForView(job.parts),
        ready_part_paths: job.ready_part_paths,
        partial_output_path: job.partial_output_path ?? null,
        partial_output: sanitizePartialOutputForView(job.partial_output),
        resume_eligible: job.resume_eligible ?? null,
        completed_percent: job.completed_percent ?? null,
        last_committed_frame: job.last_committed_frame ?? null,
        last_committed_pts: job.last_committed_pts ?? null,
        assembly_error: job.assembly_error ?? null,
        draining: job.draining ?? null,
      },
    ],
  }
}

interface DraftBatchEntry {
  view: DraftBatchView
  request: CreateBatchRequest
}

function upsertBatchSummaryInList(
  prev: BatchSummaryView[],
  next: BatchSummaryView,
): BatchSummaryView[] {
  const idx = prev.findIndex((b) => b.batch_id === next.batch_id)
  if (idx < 0) return [...prev, next]
  const existing = prev[idx]
  const merged: BatchSummaryView = {
    ...next,
    mode: next.mode ?? existing.mode ?? null,
    settings_snapshot: next.settings_snapshot ?? existing.settings_snapshot ?? null,
  }
  const copy = [...prev]
  copy[idx] = merged
  return copy
}

function updateJobAcrossBatches(
  prev: BatchSummaryView[],
  jobId: string,
  next: JobSnapshotV2,
): BatchSummaryView[] {
  return prev.map((batchItem) => {
    if (!batchItem.items.some((item) => item.job_id === jobId)) return batchItem
    return {
      ...batchItem,
      items: batchItem.items.map((item) =>
        item.job_id === jobId ? mergeJobSnapshotIntoItem(item, next) : item,
      ),
    }
  })
}

function mergeJobSnapshotIntoItem(
  item: BatchSummaryView['items'][number],
  next: JobSnapshotV2,
): BatchSummaryView['items'][number] {
  return {
    ...item,
    state: next.state as BatchItemState,
    stage: next.stage,
    output_path: next.output_path ?? item.output_path ?? null,
    parts: next.parts ? sanitizePartsForView(next.parts) : item.parts,
    ready_part_paths: next.ready_part_paths ?? item.ready_part_paths,
    partial_output_path:
      next.partial_output_path !== undefined
        ? next.partial_output_path
        : item.partial_output_path ?? null,
    partial_output:
      next.partial_output !== undefined
        ? sanitizePartialOutputForView(next.partial_output)
        : item.partial_output ?? null,
    resume_eligible:
      next.resume_eligible !== undefined ? next.resume_eligible : item.resume_eligible ?? null,
    completed_percent:
      next.completed_percent !== undefined
        ? next.completed_percent
        : item.completed_percent ?? null,
    last_committed_frame:
      next.last_committed_frame !== undefined
        ? next.last_committed_frame
        : item.last_committed_frame ?? null,
    last_committed_pts:
      next.last_committed_pts !== undefined
        ? next.last_committed_pts
        : item.last_committed_pts ?? null,
    assembly_error:
      next.assembly_error !== undefined ? next.assembly_error : item.assembly_error ?? null,
    draining: next.draining !== undefined ? next.draining : item.draining ?? null,
  }
}

function createDraftId(): string {
  if (typeof globalThis.crypto?.randomUUID === 'function') {
    return globalThis.crypto.randomUUID()
  }
  return `src-${Date.now()}-${Math.random().toString(16).slice(2, 10)}`
}

export default function App() {
  const [view, setView] = useState<WorkspaceView>('upscaler')
  const [status, setStatus] = useState(initialStatus)

  // Upscaler draft state (RFC v2)
  const [mode, setMode] = useState<UpscaleMode>('upscale_only')
  const [upscaleSettings, setUpscaleSettings] = useState<UpscaleSettings>(() =>
    createDefaultUpscaleSettings(),
  )
  const [outputSettings, setOutputSettings] = useState<OutputSettings>(() =>
    createDefaultOutputSettings(''),
  )
  const [sources, setSources] = useState<DraftSourceItem[]>([])
  const [recursive, setRecursive] = useState(false)

  // Honest picker & submission feedback
  const [pickerNotice, setPickerNotice] = useState<{
    tone: 'info' | 'warn'
    text: string
  } | null>(null)
  const [submitting, setSubmitting] = useState(false)
  const [submitError, setSubmitError] = useState<ApiV2Error | null>(null)
  const [batchErrors, setBatchErrors] = useState<Record<string, ApiV2Error>>({})
  const [draftBatches, setDraftBatches] = useState<DraftBatchEntry[]>([])
  const [batches, setBatches] = useState<BatchSummaryView[]>([])
  const [progressByJobId] = useState<Record<string, UpscaleProgressSnapshot>>({})
  const [models, setModels] = useState<ModelDescriptorView[]>([])
  const [modelsStatus, setModelsStatus] = useState<'idle' | 'loading' | 'available' | 'unavailable'>(
    'unavailable',
  )
  const [coreSession, setCoreSession] = useState<CoreSessionCredentials>(initialCoreSession)
  const [retryingCore, setRetryingCore] = useState(false)
  const lastEventCursorRef = useRef<number | null>(null)
  const batchSnapshotsRef = useRef<BatchSnapshot[]>([])

  // Keep WS reducer ref synced with HTTP-created/updated batches.
  useEffect(() => {
    const existingById = new Map(batchSnapshotsRef.current.map((b) => [b.batch_id, b]))
    batchSnapshotsRef.current = batches.map((b) => {
      const prev = existingById.get(b.batch_id)
      return {
        batch_id: b.batch_id,
        state: b.state,
        settings_revision: b.settings_revision ?? prev?.settings_revision ?? 0,
        accepted_count: b.accepted_count,
        rejected_count: b.rejected_count,
        settings: prev?.settings,
        items: b.items.map((item) => ({
          input: item.input,
          job_id: item.job_id,
          state: item.state,
          error: item.error ? { ...item.error, retryable: item.error.retryable ?? false } : null,
          output_path: item.output_path ?? null,
          parts: item.parts as BatchSnapshot['items'][number]['parts'],
          ready_part_paths: item.ready_part_paths,
          partial_output_path: item.partial_output_path ?? null,
          partial_output: item.partial_output as BatchSnapshot['items'][number]['partial_output'],
          resume_eligible: item.resume_eligible ?? null,
          completed_percent: item.completed_percent ?? null,
          last_committed_frame: item.last_committed_frame ?? null,
          last_committed_pts: item.last_committed_pts ?? null,
          assembly_error: item.assembly_error ?? null,
          draining: item.draining ?? null,
        })),
      }
    })
  }, [batches])

  // API v2 client bound strictly to the in-memory Tauri loopback session.
  // In browser preview, baseUrl and token remain null (explicitly offline).
  const apiClient = useMemo(
    () =>
      createUpscaleApiV2Client({
        baseUrl: coreSession.connected ? coreSession.baseUrl : null,
        token: coreSession.connected ? coreSession.token : null,
      }),
    [coreSession.baseUrl, coreSession.connected, coreSession.token],
  )

  useEffect(() => {
    let active = true
    let timer: number | undefined

    const refresh = async () => {
      const [loadedStatus, loadedSession] = await Promise.all([
        loadShellStatus(),
        loadCoreSession(),
      ])
      if (!active) return
      setStatus(loadedStatus)
      setCoreSession(loadedSession)

      const stillStarting =
        !loadedSession.connected &&
        /starting|spawning|reading/i.test(loadedSession.statusMessage)
      if (stillStarting) {
        timer = window.setTimeout(() => {
          void refresh()
        }, 600)
      }
    }

    void refresh()
    return () => {
      active = false
      if (timer !== undefined) window.clearTimeout(timer)
    }
  }, [])

  // Load real verified model registry only once API v2 session is connected.
  useEffect(() => {
    if (!coreSession.connected || coreSession.protocolVersion !== PROTOCOL_VERSION_V2) {
      setModels([])
      setModelsStatus('unavailable')
      return
    }
    let active = true
    setModelsStatus('loading')
    void apiClient.listModels().then((res) => {
      if (!active) return
      if (!res.ok) {
        setModels([])
        setModelsStatus('unavailable')
        return
      }
      setModels(
        res.data.map((m) => ({
          model_id: m.model_id,
          display_name: m.display_name,
          family: m.family,
          verification_state: m.verification_state,
          license_summary: m.license_id ?? m.license_status ?? null,
        })),
      )
      setModelsStatus('available')
    })
    return () => {
      active = false
    }
  }, [apiClient, coreSession.connected, coreSession.protocolVersion])

  // Subscribe to durable /api/v2/events WebSocket using auth frame (never URL token).
  useEffect(() => {
    if (!coreSession.connected || coreSession.protocolVersion !== PROTOCOL_VERSION_V2) {
      return
    }
    const wsUrl = apiClient.buildEventsWebSocketUrl()
    const authFrame = apiClient.createEventsAuthFrame()
    if (!wsUrl || !authFrame || typeof WebSocket === 'undefined') {
      return
    }

    const socket = new WebSocket(wsUrl)
    socket.addEventListener('open', () => {
      socket.send(JSON.stringify(authFrame))
    })
    socket.addEventListener('message', (msg) => {
      if (typeof msg.data !== 'string') return
      let parsed: WsV2Envelope<unknown>
      try {
        parsed = JSON.parse(msg.data) as WsV2Envelope<unknown>
      } catch {
        return
      }
      const res = applyWsV2EventToBatches(
        batchSnapshotsRef.current,
        lastEventCursorRef.current,
        parsed,
      )
      if (!res.applied) return
      lastEventCursorRef.current = res.lastSeq
      batchSnapshotsRef.current = res.batches
      setBatches((prev) => {
        let nextList = prev
        for (const snap of res.batches) {
          nextList = upsertBatchSummaryInList(
            nextList,
            toBatchSummary(snap, res.lastSeq),
          )
        }
        return nextList
      })
    })
    return () => {
      socket.close()
    }
  }, [apiClient, coreSession.connected, coreSession.protocolVersion])

  const handleRetryCore = useCallback(async () => {
    setRetryingCore(true)
    try {
      const nextSession = await retryCoreConnection()
      const nextStatus = await loadShellStatus()
      setCoreSession(nextSession)
      setStatus(nextStatus)
    } finally {
      setRetryingCore(false)
    }
  }, [])

  const backend = useMemo<BackendAvailability>(() => {
    if (coreSession.connected && coreSession.protocolVersion === PROTOCOL_VERSION_V2) {
      return {
        connected: true,
        protocolVersion: coreSession.protocolVersion,
        statusMessage: coreSession.statusMessage,
      }
    }
    return {
      connected: false,
      protocolVersion: coreSession.protocolVersion,
      statusMessage: coreSession.statusMessage,
    }
  }, [coreSession.connected, coreSession.protocolVersion, coreSession.statusMessage])

  const addSourceEntries = useCallback(
    async (entries: SourceEntry[]) => {
      if (entries.length === 0) return

      const toAdd: DraftSourceItem[] = []
      const existingKeys = new Set(sources.map((s) => normalizeSourceKey(s.kind, s.path)))
      let skippedDuplicates = 0

      for (const entry of entries) {
        const trimmed = entry.path.trim()
        if (!trimmed) continue
        const key = normalizeSourceKey(entry.kind, trimmed)
        if (existingKeys.has(key)) {
          skippedDuplicates += 1
          continue
        }
        existingKeys.add(key)
        toAdd.push({
          id: createDraftId(),
          kind: entry.kind,
          path: trimmed,
          localCheck: { status: 'unchecked', message: 'Inspecting local path…' },
        })
      }

      if (toAdd.length === 0) {
        if (skippedDuplicates > 0) {
          setPickerNotice({
            tone: 'info',
            text: `Skipped ${skippedDuplicates} duplicate source${skippedDuplicates === 1 ? '' : 's'}.`,
          })
        }
        return
      }

      setSources((prev) => [...prev, ...toAdd])
      setSubmitError(null)
      if (skippedDuplicates > 0) {
        setPickerNotice({
          tone: 'info',
          text: `Added ${toAdd.length} source${toAdd.length === 1 ? '' : 's'} (skipped ${skippedDuplicates} duplicate${skippedDuplicates === 1 ? '' : 's'}).`,
        })
      } else {
        setPickerNotice(null)
      }

      const inspections = await Promise.all(
        toAdd.map(async (item) => {
          const inspection = await inspectUpscaleSourcePath(item.path)
          return {
            id: item.id,
            localCheck: mapInspectionToLocalCheck(inspection, item.kind),
          }
        }),
      )

      const byId = new Map(inspections.map((r) => [r.id, r.localCheck]))
      setSources((prev) =>
        prev.map((item) => {
          const nextCheck = byId.get(item.id)
          return nextCheck ? { ...item, localCheck: nextCheck } : item
        }),
      )
    },
    [sources],
  )

  const handleAddFiles = useCallback(async () => {
    const result = await pickUpscaleFiles('Select video files to upscale')
    if (result.status === 'selected') {
      await addSourceEntries(result.paths.map((path) => ({ kind: 'file', path })))
      return
    }
    if (result.status === 'cancelled') {
      return
    }
    setPickerNotice({
      tone: 'warn',
      text:
        result.message ??
        `File picker returned status "${result.status}". Use manual absolute path entry if needed.`,
    })
  }, [addSourceEntries])

  const handleAddFolder = useCallback(async () => {
    const result = await pickUpscaleFolder('Select source folder to upscale')
    if (result.status === 'selected') {
      await addSourceEntries(result.paths.map((path) => ({ kind: 'directory', path })))
      return
    }
    if (result.status === 'cancelled') {
      return
    }
    setPickerNotice({
      tone: 'warn',
      text:
        result.message ??
        `Folder picker returned status "${result.status}". Use manual absolute path entry if needed.`,
    })
  }, [addSourceEntries])

  const handleAddManualPath = useCallback(
    (entry: SourceEntry) => {
      void addSourceEntries([entry])
    },
    [addSourceEntries],
  )

  const handleRemoveSource = useCallback((id: string) => {
    setSources((prev) => prev.filter((item) => item.id !== id))
    setSubmitError(null)
  }, [])

  const handleBrowseOutputRoot = useCallback(async () => {
    const result = await pickOutputDirectory('Select output root directory')
    if (result.status === 'selected' && result.paths[0]) {
      setOutputSettings((prev) => ({ ...prev, output_root: result.paths[0] }))
      setPickerNotice(null)
      return
    }
    if (result.status === 'cancelled') return
    setPickerNotice({
      tone: 'warn',
      text: result.message ?? `Output directory picker returned status "${result.status}".`,
    })
  }, [])

  const handleBrowseTempRoot = useCallback(async () => {
    const result = await pickOutputDirectory('Select temporary workspace directory')
    if (result.status === 'selected' && result.paths[0]) {
      setOutputSettings((prev) => ({ ...prev, temp_root: result.paths[0] }))
      setPickerNotice(null)
      return
    }
    if (result.status === 'cancelled') return
    setPickerNotice({
      tone: 'warn',
      text: result.message ?? `Temporary directory picker returned status "${result.status}".`,
    })
  }, [])

  const preflightChecks = useMemo<PreflightCheck[]>(() => {
    const checks: PreflightCheck[] = []

    checks.push({
      id: 'core-connection',
      label: 'Core backend API v2',
      status: backend.connected ? 'ready' : 'blocked',
      detail: backend.connected
        ? `Connected using protocol_version ${PROTOCOL_VERSION_V2}.`
        : 'Not connected. No loopback API v2 session is active in this desktop shell.',
    })

    const blockedSources = sources.filter(
      (s) =>
        s.localCheck?.status === 'missing' ||
        s.localCheck?.status === 'reparse_blocked' ||
        s.localCheck?.status === 'invalid',
    )
    if (sources.length === 0) {
      checks.push({
        id: 'sources',
        label: 'Source manifest',
        status: 'pending',
        detail: 'Add one or more absolute local files or folders to prepare a batch.',
      })
    } else if (blockedSources.length > 0) {
      checks.push({
        id: 'sources',
        label: 'Source manifest',
        status: 'blocked',
        detail: `${blockedSources.length} source${blockedSources.length === 1 ? '' : 's'} failed non-authoritative local checks (missing, invalid, or reparse point).`,
      })
    } else {
      checks.push({
        id: 'sources',
        label: 'Source manifest',
        status: 'pending',
        detail: `${sources.length} draft source${sources.length === 1 ? '' : 's'} queued. Authoritative directory expansion and media probing await backend.`,
      })
    }

    if (!outputSettings.output_root.trim()) {
      checks.push({
        id: 'output-root',
        label: 'Output root & collision check',
        status: 'blocked',
        detail: 'Set an absolute output_root directory before submitting.',
      })
    } else if (!isValidLocalAbsolutePath(outputSettings.output_root)) {
      checks.push({
        id: 'output-root',
        label: 'Output root & collision check',
        status: 'blocked',
        detail: 'output_root must be a valid local absolute path.',
      })
    } else {
      checks.push({
        id: 'output-root',
        label: 'Output root & collision check',
        status: 'pending',
        detail: `overwrite=${outputSettings.overwrite}. Collision verification awaits backend preflight.`,
      })
    }

    checks.push({
      id: 'color-policy',
      label: 'Color policy (sdr_bt709_only)',
      status: 'pending',
      detail:
        'Unprobed. Backend preflight will reject HDR or wide-gamut inputs with unsupported_color_profile.',
    })

    checks.push({
      id: 'model-registry',
      label: 'Model verification & license',
      status: mode === 'restore_only' ? 'pending' : models.length > 0 ? 'pending' : 'blocked',
      detail:
        mode === 'restore_only'
          ? 'Upscale skipped (upscale: null). Restoration model verification awaits backend.'
          : models.length > 0
            ? `${models.length} model descriptor(s) received; server validates compatibility before job creation.`
            : 'Unavailable. GET /api/v2/models has not returned verified model descriptors.',
    })

    if (mode === 'restore_only') {
      checks.push({
        id: 'segmentation',
        label: 'Long-video segmentation plan',
        status: 'ready',
        detail:
          'restore_only sends upscale: null per RFC v2; backend applies segmented durable part defaults (>300s auto, 300s target, ±30s hard-cut snap, keep_parts=true).',
      })
    } else {
      const segErrors = validateSegmentationSettings(upscaleSettings.segmentation)
      if (segErrors.length > 0) {
        checks.push({
          id: 'segmentation',
          label: 'Long-video segmentation plan',
          status: 'blocked',
          detail: segErrors[0].message,
        })
      } else {
        checks.push({
          id: 'segmentation',
          label: 'Long-video segmentation plan',
          status: 'ready',
          detail: `enabled=${String(upscaleSettings.segmentation.enabled)}, target=${upscaleSettings.segmentation.target_part_duration_seconds}s, snap=±${upscaleSettings.segmentation.hard_cut_snap_tolerance_seconds}s, keep_parts=${String(upscaleSettings.segmentation.keep_parts)}.`,
        })
      }
    }

    if (mode === 'restore_then_upscale' || mode === 'restore_only') {
      checks.push({
        id: 'restoration-subset',
        label: 'Restoration settings snapshot',
        status: 'blocked',
        detail:
          mode === 'restore_only'
            ? 'Demosaic-only mode requires restoration_settings or profile_id from the restoration workflow before submission.'
            : 'Combined mode requires restoration_settings or profile_id from the restoration workflow before submission.',
      })
    }

    return checks
  }, [
    backend.connected,
    mode,
    models.length,
    outputSettings.output_root,
    outputSettings.overwrite,
    sources,
    upscaleSettings.segmentation,
  ])

  const preflightBlocked = useMemo(
    () => preflightChecks.some((check) => check.status === 'blocked'),
    [preflightChecks],
  )

  const submitBlockerReason = useMemo(() => {
    if (!backend.connected) {
      return 'Core backend API v2 is not connected. Submission is disabled until a loopback session is active.'
    }
    if (sources.length === 0) {
      return 'Add at least one file or folder before submitting.'
    }
    if (!outputSettings.output_root.trim() || !isValidLocalAbsolutePath(outputSettings.output_root)) {
      return 'Enter a valid local absolute output_root directory.'
    }
    if (mode === 'restore_only') {
      return 'Demosaic-only mode requires restoration_settings or profile_id before submitting.'
    }
    if (mode === 'restore_then_upscale') {
      return 'Restore + Upscale requires restoration_settings or profile_id before submitting.'
    }
    if (preflightBlocked) {
      return 'Resolve blocked preflight checks before submitting.'
    }
    return null
  }, [backend.connected, mode, outputSettings.output_root, preflightBlocked, sources.length])

  const handleStageDraftBatch = useCallback(() => {
    if (sources.length === 0) {
      setSubmitError({
        code: 'validation_error',
        message: 'Add at least one file or folder before staging a batch.',
        retryable: false,
      })
      return
    }
    const frozenRequest = freezeCreateBatchRequest({
      sources: sources.map((s) => ({ kind: s.kind, path: s.path })),
      recursive,
      on_error: 'continue',
      mode,
      profile_id: null,
      restoration_settings: null,
      upscale: mode === 'restore_only' ? null : upscaleSettings,
      output: outputSettings,
    })
    const snapshotView = buildBatchSettingsSnapshotView(
      mode,
      frozenRequest.upscale,
      frozenRequest.output,
      frozenRequest.profile_id,
    )
    const draftId = createDraftId()
    const blockerReason = !backend.connected
      ? 'Core backend API v2 is not connected.'
      : mode === 'restore_only' || mode === 'restore_then_upscale'
        ? `${MODE_DISPLAY_LABELS[mode]} requires restoration_settings or profile_id before submitting.`
        : !frozenRequest.output.output_root.trim() ||
            !isValidLocalAbsolutePath(frozenRequest.output.output_root)
          ? 'Set a valid local absolute output_root before submitting.'
          : null

    const entry: DraftBatchEntry = {
      request: frozenRequest,
      view: {
        id: draftId,
        label: `Draft Batch ${draftBatches.length + 1}`,
        mode,
        recursive,
        sources: sources.map((s) => ({ ...s })),
        settings_snapshot: snapshotView,
        blocker_reason: blockerReason,
      },
    }
    setDraftBatches((prev) => [...prev, entry])
    setSources([])
    setSubmitError(null)
    setPickerNotice({
      tone: 'info',
      text: `Staged ${entry.view.label} (${MODE_DISPLAY_LABELS[mode]}) with ${entry.view.sources.length} source${entry.view.sources.length === 1 ? '' : 's'}. Later edits will not affect this batch.`,
    })
  }, [backend.connected, draftBatches.length, mode, outputSettings, recursive, sources, upscaleSettings])

  const handleRemoveDraftBatch = useCallback((draftId: string) => {
    setDraftBatches((prev) => prev.filter((d) => d.view.id !== draftId))
    setBatchErrors((prev) => {
      if (!(draftId in prev)) return prev
      const next = { ...prev }
      delete next[draftId]
      return next
    })
  }, [])

  const handleSubmitDraftBatch = useCallback(
    async (draftId: string) => {
      const target = draftBatches.find((d) => d.view.id === draftId)
      if (!target) return
      const localErrors = validateCreateBatchRequest(target.request)
      if (localErrors.length > 0) {
        setBatchErrors((prev) => ({ ...prev, [draftId]: localErrors[0] }))
        return
      }
      setSubmitting(true)
      setBatchErrors((prev) => {
        if (!(draftId in prev)) return prev
        const next = { ...prev }
        delete next[draftId]
        return next
      })
      try {
        const res = await apiClient.createBatch(target.request)
        if (!res.ok) {
          setBatchErrors((prev) => ({ ...prev, [draftId]: res.error }))
          return
        }
        setBatches((prev) =>
          upsertBatchSummaryInList(
            prev,
            toBatchSummary(res.data, null, target.view.settings_snapshot),
          ),
        )
        setDraftBatches((prev) => prev.filter((d) => d.view.id !== draftId))
      } finally {
        setSubmitting(false)
      }
    },
    [apiClient, draftBatches],
  )

  const handleSubmitBatch = useCallback(async () => {
    const request = freezeCreateBatchRequest({
      sources: sources.map((s) => ({ kind: s.kind, path: s.path })),
      recursive,
      on_error: 'continue',
      mode,
      profile_id: null,
      restoration_settings: null,
      upscale: mode === 'restore_only' ? null : upscaleSettings,
      output: outputSettings,
    })
    const localErrors = validateCreateBatchRequest(request)
    if (localErrors.length > 0) {
      setSubmitError(localErrors[0])
      return
    }
    const snapshotView = buildBatchSettingsSnapshotView(
      mode,
      request.upscale,
      request.output,
      request.profile_id,
    )

    setSubmitting(true)
    setSubmitError(null)
    try {
      const res = await apiClient.createBatch(request)
      if (!res.ok) {
        setSubmitError(res.error)
        return
      }
      setBatches((prev) =>
        upsertBatchSummaryInList(prev, toBatchSummary(res.data, null, snapshotView)),
      )
    } finally {
      setSubmitting(false)
    }
  }, [apiClient, mode, outputSettings, recursive, sources, upscaleSettings])

  const handleSubmitSingle = useCallback(async () => {
    if (sources.length !== 1 || sources[0].kind !== 'file') {
      setSubmitError({
        code: 'validation_error',
        message: 'Submit Single requires exactly one explicit file entry.',
        retryable: false,
      })
      return
    }
    const inputPath = sources[0].path
    const frozenBatch = freezeCreateBatchRequest({
      sources: [{ kind: 'file', path: inputPath }],
      recursive: false,
      on_error: 'continue',
      mode,
      profile_id: null,
      restoration_settings: null,
      upscale: mode === 'restore_only' ? null : upscaleSettings,
      output: outputSettings,
    })
    const request = {
      input: inputPath,
      mode: frozenBatch.mode,
      profile_id: frozenBatch.profile_id,
      restoration_settings: frozenBatch.restoration_settings,
      upscale: frozenBatch.upscale,
      output: frozenBatch.output,
    }
    const localErrors = validateCreateJobRequest(request)
    if (localErrors.length > 0) {
      setSubmitError(localErrors[0])
      return
    }
    const snapshotView = buildBatchSettingsSnapshotView(
      frozenBatch.mode,
      frozenBatch.upscale,
      frozenBatch.output,
      frozenBatch.profile_id,
    )

    setSubmitting(true)
    setSubmitError(null)
    try {
      const res = await apiClient.createJob(request)
      if (!res.ok) {
        setSubmitError(res.error)
        return
      }
      if ('batch_id' in res.data && 'items' in res.data && Array.isArray(res.data.items)) {
        setBatches((prev) =>
          upsertBatchSummaryInList(
            prev,
            toBatchSummary(res.data as BatchCreateResponse, null, snapshotView),
          ),
        )
      } else {
        setBatches((prev) =>
          upsertBatchSummaryInList(
            prev,
            toSingleJobBatchSummary(res.data as JobSnapshotV2, inputPath, snapshotView),
          ),
        )
      }
    } finally {
      setSubmitting(false)
    }
  }, [apiClient, mode, outputSettings, sources, upscaleSettings])

  const handlePauseBatch = useCallback(
    async (batchId: string) => {
      const res = await apiClient.pauseBatch(batchId)
      if (!res.ok) {
        setBatchErrors((prev) => ({ ...prev, [batchId]: res.error }))
        return
      }
      setBatches((prev) => upsertBatchSummaryInList(prev, toBatchSummary(res.data)))
    },
    [apiClient],
  )

  const handleResumeBatch = useCallback(
    async (batchId: string) => {
      const res = await apiClient.resumeBatch(batchId)
      if (!res.ok) {
        setBatchErrors((prev) => ({ ...prev, [batchId]: res.error }))
        return
      }
      setBatches((prev) => upsertBatchSummaryInList(prev, toBatchSummary(res.data)))
    },
    [apiClient],
  )

  const handleStopBatch = useCallback(
    async (batchId: string) => {
      const res = await apiClient.stopBatch(batchId)
      if (!res.ok) {
        setBatchErrors((prev) => ({ ...prev, [batchId]: res.error }))
        return
      }
      setBatches((prev) => upsertBatchSummaryInList(prev, toBatchSummary(res.data)))
    },
    [apiClient],
  )

  const handleCancelBatch = useCallback(
    async (batchId: string) => {
      const res = await apiClient.cancelBatch(batchId)
      if (!res.ok) {
        setBatchErrors((prev) => ({ ...prev, [batchId]: res.error }))
        return
      }
      setBatches((prev) => upsertBatchSummaryInList(prev, toBatchSummary(res.data)))
    },
    [apiClient],
  )

  const handlePauseJob = useCallback(
    async (jobId: string) => {
      const res = await apiClient.pauseJob(jobId)
      if (!res.ok) {
        setSubmitError(res.error)
        return
      }
      setBatches((prev) => updateJobAcrossBatches(prev, jobId, res.data))
    },
    [apiClient],
  )

  const handleResumeJob = useCallback(
    async (jobId: string) => {
      const res = await apiClient.resumeJob(jobId)
      if (!res.ok) {
        setSubmitError(res.error)
        return
      }
      setBatches((prev) => updateJobAcrossBatches(prev, jobId, res.data))
    },
    [apiClient],
  )

  const handleStopJob = useCallback(
    async (jobId: string) => {
      const res = await apiClient.stopJob(jobId)
      if (!res.ok) {
        setSubmitError(res.error)
        return
      }
      setBatches((prev) => updateJobAcrossBatches(prev, jobId, res.data))
    },
    [apiClient],
  )

  const handleCancelJob = useCallback(
    async (jobId: string) => {
      const res = await apiClient.cancelJob(jobId)
      if (!res.ok) {
        setSubmitError(res.error)
        return
      }
      setBatches((prev) => updateJobAcrossBatches(prev, jobId, res.data))
    },
    [apiClient],
  )

  const handleOpenOutputPath = useCallback(async (path: string) => {
    const result = await openLocalOutputPath(path)
    if (result.status === 'opened') {
      setPickerNotice({
        tone: 'info',
        text: `Opened verified local output: ${result.path}`,
      })
      return
    }
    setPickerNotice({
      tone: 'warn',
      text: result.message ?? `Could not open local output (${result.status}): ${path}`,
    })
  }, [])

  return (
    <MotionConfig reducedMotion="user">
      <motion.main
        className="studio-frame"
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ duration: 0.32, ease: 'easeOut' }}
      >
        <header className="topbar">
          <a
            className="brand"
            href="#upscaler"
            onClick={(e) => {
              e.preventDefault()
              setView('upscaler')
            }}
            aria-label="Nirmal Studio home"
          >
            <span className="brand-mark" aria-hidden="true">
              N
            </span>
            <span>{status.appName}</span>
          </a>

          <nav className="workspace-nav" aria-label="Studio workspace views">
            <button
              type="button"
              className={`workspace-tab${view === 'upscaler' ? ' workspace-tab-active' : ''}`}
              aria-pressed={view === 'upscaler'}
              onClick={() => setView('upscaler')}
            >
              Upscaler
            </button>
            <button
              type="button"
              className={`workspace-tab${view === 'status' ? ' workspace-tab-active' : ''}`}
              aria-pressed={view === 'status'}
              onClick={() => setView('status')}
            >
              Runtime Status
            </button>
          </nav>

          <div className="topbar-meta">
            <span className="topbar-connection">
              <span
                className={`status-dot${backend.connected ? ' status-dot-ready' : ''}`}
                aria-hidden="true"
              />
              {backend.connected ? 'API v2 connected' : 'Backend offline'}
            </span>
            <span className="stage-tag">API v{PROTOCOL_VERSION_V2}</span>
            <span className="version-label">v{status.appVersion}</span>
          </div>
        </header>

        {view === 'upscaler' ? (
          <div className="upscale-workspace" id="upscaler">
            <div className="upscale-workspace-header">
              <div>
                <p className="eyebrow">API v2 Upscaler Workspace</p>
                <h1>Video upscaling &amp; batch queue.</h1>
                <p className="upscale-workspace-subtitle">
                  Stage or submit independent batches in Demosaic only, Upscale only, or Demosaic +
                  Upscale mode. Each batch locks its own settings snapshot with durable ~5-minute
                  parts and graceful Stop.
                </p>
              </div>
              <span className="protocol-label">Protocol {PROTOCOL_VERSION_V2} contract</span>
            </div>

            {pickerNotice && (
              <p
                className={`upscale-notice${pickerNotice.tone === 'warn' ? ' upscale-notice-warn' : ''}`}
                role="status"
              >
                {pickerNotice.text}
              </p>
            )}

            <PresetModePanel
              mode={mode}
              onModeChange={setMode}
              settings={upscaleSettings}
              onSettingsChange={setUpscaleSettings}
              models={models}
              modelsStatus={modelsStatus}
              backend={backend}
              hasRestorationSettings={false}
              restorationProfileId={null}
              disabled={submitting}
            />

            <OutputPreflightPanel
              output={outputSettings}
              onOutputChange={setOutputSettings}
              preflightChecks={preflightChecks}
              onBrowseOutputRoot={() => {
                void handleBrowseOutputRoot()
              }}
              onBrowseTempRoot={() => {
                void handleBrowseTempRoot()
              }}
              disabled={submitting}
            />

            <BatchQueuePanel
              sources={sources}
              recursive={recursive}
              onRecursiveChange={setRecursive}
              activeMode={mode}
              onAddFiles={() => {
                void handleAddFiles()
              }}
              onAddFolder={() => {
                void handleAddFolder()
              }}
              onAddManualPath={handleAddManualPath}
              onRemoveSource={handleRemoveSource}
              draftBatches={draftBatches.map((d) => d.view)}
              onStageDraftBatch={handleStageDraftBatch}
              onRemoveDraftBatch={handleRemoveDraftBatch}
              onSubmitDraftBatch={(draftId) => {
                void handleSubmitDraftBatch(draftId)
              }}
              backend={backend}
              preflightBlocked={preflightBlocked}
              submitBlockerReason={submitBlockerReason}
              submitError={submitError}
              batchErrors={batchErrors}
              submitting={submitting}
              onSubmitBatch={() => {
                void handleSubmitBatch()
              }}
              onSubmitSingle={() => {
                void handleSubmitSingle()
              }}
              batches={batches}
              progressByJobId={progressByJobId}
              controlsDisabled={!backend.connected}
              onPauseBatch={(id) => {
                void handlePauseBatch(id)
              }}
              onResumeBatch={(id) => {
                void handleResumeBatch(id)
              }}
              onStopBatch={(id) => {
                void handleStopBatch(id)
              }}
              onCancelBatch={(id) => {
                void handleCancelBatch(id)
              }}
              onPauseJob={(id) => {
                void handlePauseJob(id)
              }}
              onResumeJob={(id) => {
                void handleResumeJob(id)
              }}
              onStopJob={(id) => {
                void handleStopJob(id)
              }}
              onCancelJob={(id) => {
                void handleCancelJob(id)
              }}
              onOpenOutputPath={(path) => {
                void handleOpenOutputPath(path)
              }}
            />
          </div>
        ) : (
          <>
            <section className="hero" id="overview" aria-labelledby="hero-title">
              <div className="hero-copy">
                <p className="eyebrow">Local video restoration · desktop shell</p>
                <h1 id="hero-title">A foundation for careful restoration.</h1>
                <p className="hero-description">
                  Nirmal Studio is being built as a local-first workspace for video restoration.
                  This shell reports the desktop runtime status contract honestly while API v2
                  backend workers are being integrated.
                </p>
              </div>
              <div className="emblem-panel" aria-label="Decorative wireframe emblem">
                <Suspense fallback={<div className="emblem-fallback" aria-hidden="true" />}>
                  <StudioEmblem />
                </Suspense>
                <span className="emblem-caption">NIRMAL / STUDIO</span>
              </div>
            </section>

            <section className="status-panel" aria-labelledby="status-title">
              <div className="panel-heading">
                <div>
                  <p className="eyebrow">Current system state</p>
                  <h2 id="status-title">Runtime connection</h2>
                </div>
                <span className="protocol-label">Shell Protocol {status.protocolVersion}</span>
              </div>

              <dl className="status-list">
                <div className="status-row">
                  <dt>Core runtime scaffold</dt>
                  <dd>
                    <StatusValue ready={status.coreRuntimePresent}>
                      {status.coreRuntimePresent ? 'Present in repository' : 'Not detected'}
                    </StatusValue>
                  </dd>
                </div>
                <div className="status-row">
                  <dt>Core process</dt>
                  <dd>
                    <StatusValue ready={status.coreProcessConnected}>
                      {status.coreProcessConnected ? 'Connected' : 'Not connected'}
                    </StatusValue>
                  </dd>
                </div>
                <div className="status-row">
                  <dt>Video processing workers</dt>
                  <dd>
                    <StatusValue ready={status.processingWorkersReady}>
                      {status.processingWorkersReady ? 'Ready' : 'Not implemented'}
                    </StatusValue>
                  </dd>
                </div>
              </dl>

              <p className="status-message">{status.statusMessage}</p>
              <div style={{ padding: '0 30px 24px', display: 'flex', gap: 10, alignItems: 'center', flexWrap: 'wrap' }}>
                <button
                  type="button"
                  className="nirmal-upscale-btn nirmal-upscale-btn-sm"
                  disabled={retryingCore}
                  onClick={() => {
                    void handleRetryCore()
                  }}
                >
                  {retryingCore ? 'Reconnecting…' : 'Reconnect Core Server'}
                </button>
                {status.sessionId && (
                  <code style={{ fontSize: 11, color: '#9ca29d' }}>
                    session: {status.sessionId}
                  </code>
                )}
              </div>
            </section>

            <footer className="stage-note">
              <span className="note-marker" aria-hidden="true">01</span>
              <p>
                This shell has not connected to <code>nirmal-core</code>. Video processing workers
                and the full Stage 5 product interface are not implemented yet.
              </p>
            </footer>
          </>
        )}
      </motion.main>
    </MotionConfig>
  )
}
