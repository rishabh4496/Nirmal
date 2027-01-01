/** Submits the configured deck to API v2 and records the accepted work in the queue store. */
import { createBatchViewFromCreateResponse } from '../components/upscale/v2QueueState.ts'
import type { BatchSummaryView } from '../components/upscale/types.ts'
import type { CoreConnection } from '../lib/coreClient.ts'
import { licenseAccepted, pushLicenseChoice } from '../lib/licenseAcceptance.ts'
import {
  createUpscaleApiV2Client,
  restoreStillImageV2,
  type UpscaleSource,
} from '../lib/upscaleApiV2.ts'
import { queueActions, queueStore } from '../stores/queueStore.ts'
import { stageStore } from '../stores/stageStore.ts'
import { telemetryActions } from '../stores/telemetryStore.ts'
import { readBuildContext, stillOutputPath } from './deckModel.tsx'

export type SubmitKind = 'now' | 'queue'
export interface SubmitResult {
  ok: boolean
  message: string
}

export function coreBaseUrl(connection: CoreConnection): string | null {
  return connection.connected && connection.port !== null ? `http://127.0.0.1:${connection.port}` : null
}

/** Brush strokes and reference frames belong to one file, so those runs never fan out. */
export function queueSources(): UpscaleSource[] {
  const { mediaBin, activeMedia } = stageStore.getState()
  const { coverageMode, faceIdentity } = queueStore.getState()
  const mediaBound = coverageMode === 'manual_brush' || faceIdentity.reference_frame_index != null
  const videos = mediaBound ? [activeMedia] : mediaBin
  return videos.flatMap((item) => (item && item.mediaKind === 'video' ? [{ kind: 'file' as const, path: item.path }] : []))
}

function record(view: BatchSummaryView): void {
  queueActions.upsertBatch(view)
  telemetryActions.setJobState('QUEUED')
}

export async function submitDeck(
  connection: CoreConnection,
  kind: SubmitKind,
  fetchImpl?: typeof fetch,
): Promise<SubmitResult> {
  const baseUrl = coreBaseUrl(connection)
  const media = stageStore.getState().activeMedia
  if (!baseUrl || !connection.sessionToken) return { ok: false, message: connection.statusMessage }
  if (!media) return { ok: false, message: 'Add a video or image first.' }

  const config = { baseUrl, token: connection.sessionToken, ...(fetchImpl ? { fetchImpl } : {}) }
  const accepted = licenseAccepted()
  await pushLicenseChoice(baseUrl, { Authorization: `Bearer ${connection.sessionToken}` }, fetchImpl ?? fetch)
  const queue = queueStore.getState()

  if (media.mediaKind === 'image') {
    const face = queue.faceIdentity
    const result = await restoreStillImageV2(config, {
      input_path: media.path,
      output_path: stillOutputPath(queue.output.output_root, media.name),
      performance_mode: queue.performanceMode,
      restore_general_enabled: queue.restoration.restore_general_enabled ?? true,
      face_enhancement_enabled: face.face_enhancement_enabled,
      face_backend: face.face_backend,
      face_identity_lock_enabled: face.face_identity_lock_enabled,
      allow_non_commercial_identity_models: face.allow_non_commercial_identity_models === true,
      output_format: 'lossless',
    })
    return result.ok ? { ok: true, message: 'Image restored.' } : { ok: false, message: result.error.message }
  }

  const client = createUpscaleApiV2Client(config)
  const context = readBuildContext(accepted)
  const meta = {
    outputRoot: queue.output.output_root,
    tempRoot: queue.output.temp_root,
    outputContainer: queue.output.container,
  }

  if (kind === 'now') {
    const request = queueActions.buildJobRequest(media.path, context)
    if (!request) return { ok: false, message: 'Enable format conversion or subtitles.' }
    const result = await client.createJob(request)
    if (!result.ok) return { ok: false, message: result.error.message }
    record(createBatchViewFromCreateResponse({
      batch_id: result.data.batch_id,
      state: result.data.state,
      accepted_count: 1,
      rejected_count: 0,
      items: [{ input: media.path, job_id: result.data.job_id, state: result.data.state, error: null }],
    }, { ...meta, mode: request.mode }))
    return { ok: true, message: 'Job started.' }
  }

  const sources = queueSources()
  if (sources.length === 0) return { ok: false, message: 'Only videos can be queued.' }
  const request = queueActions.buildBatchRequest(sources, context)
  if (!request) return { ok: false, message: 'Enable format conversion or subtitles.' }
  const result = await client.createBatch(request)
  if (!result.ok) return { ok: false, message: result.error.message }
  record(createBatchViewFromCreateResponse(result.data, { ...meta, mode: request.mode }))
  const rejected = result.data.rejected_count
  return {
    ok: result.data.accepted_count > 0,
    message: `${result.data.accepted_count} queued${rejected > 0 ? `, ${rejected} rejected` : ''}.`,
  }
}
