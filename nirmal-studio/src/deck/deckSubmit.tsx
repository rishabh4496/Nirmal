/** Submits the configured deck to API v2 and records the accepted work in the queue store. */
import { createBatchViewFromCreateResponse } from '../components/upscale/v2QueueState.ts'
import type { BatchSummaryView } from '../components/upscale/types.ts'
import type { CoreConnection } from '../lib/coreClient.ts'
import { licenseAccepted, pushLicenseChoice } from '../lib/licenseAcceptance.ts'
import {
  createUpscaleApiV2Client,
  restoreStillImageV2,
  type StillImageRestoreRequestV2,
  type UpscaleSource,
} from '../lib/upscaleApiV2.ts'
import type { SensitivityLevel } from '../contracts/opticalStudioContract.ts'
import { isBrowserOnlyPath } from '../stage/browserStaging.ts'
import { isStageEnabled, queueActions, queueStore, resolveUpscaleFactor, type QueueStoreState } from '../stores/queueStore.ts'
import { stageStore } from '../stores/stageStore.ts'
import { telemetryActions } from '../stores/telemetryStore.ts'
import { LTX_MODEL_ID, cropCornersToRoiBox, readBuildContext, stillOutputPath } from './deckModel.tsx'

export type SubmitKind = 'now' | 'queue'
export interface SubmitResult {
  ok: boolean
  message: string
}

/** The LTX de-mosaic model and identity lock are the non-commercial paths the license gate covers. */
function requiresNonCommercialLicense(queue: QueueStoreState): boolean {
  return queue.restoration.model_id === LTX_MODEL_ID || queue.faceIdentity.face_identity_lock_enabled
}

export function coreBaseUrl(connection: CoreConnection): string | null {
  return connection.connected && connection.port !== null ? `http://127.0.0.1:${connection.port}` : null
}

/**
 * Brush strokes and an active face reference belong to one file, so those runs never fan out.
 * A frame reference only binds while face work is on; a leftover frame index must not pin the queue.
 */
export function queueSources(): UpscaleSource[] {
  const { mediaBin, activeMedia } = stageStore.getState()
  const { coverageMode, faceIdentity } = queueStore.getState()
  const faceActive = faceIdentity.face_enhancement_enabled || faceIdentity.face_identity_lock_enabled
  const mediaBound = coverageMode === 'manual_brush' || (faceActive && faceIdentity.reference_frame_index != null)
  const videos = mediaBound ? [activeMedia] : mediaBin
  return videos.flatMap((item) => (item && item.mediaKind === 'video' ? [{ kind: 'file' as const, path: item.path }] : []))
}

/**
 * The still-image route takes the same blur, upscale, face, and LoRA choices as a batch run, so it carries them too.
 * Face reference and LoRA entries follow the batch builder: a reference binds only while face work is on,
 * and disabled or pathless LoRA entries are dropped.
 */
/** Detector threshold the still route takes for each sensitivity level; a lower threshold finds more regions. */
export const STILL_DETECT_THRESHOLD: Readonly<Record<SensitivityLevel, number>> = { low: 0.5, balanced: 0.35, aggressive: 0.2 }

/** The still-route body plus `detect_threshold`, which Core accepts but the studio wire type does not declare yet. */
export type StillImageRestoreBody = StillImageRestoreRequestV2 & { detect_threshold: number }

/**
 * The still-image route takes the same blur, upscale, face, and LoRA choices as a batch run, so it carries them too.
 * Face reference and LoRA entries follow the batch builder: a reference binds only while face work is on,
 * and disabled or pathless LoRA entries are dropped. The scale resolves against the image's own size when the
 * target is a size, so the route never falls back to Core's default 2x.
 */
export function stillImageSettings(
  queue: QueueStoreState,
  media?: { width: number; height: number } | null,
): Partial<StillImageRestoreRequestV2> {
  const { faceIdentity, restoration, upscale } = queue
  const faceActive = faceIdentity.face_enhancement_enabled || faceIdentity.face_identity_lock_enabled
  const deblur = isStageEnabled(queue, 'deblur')
  const configuredBlur = restoration.blur_backend ?? 'auto'
  const factor = resolveUpscaleFactor(upscale.scale, media)
  return {
    restoration_model_id: restoration.model_id,
    // Blur rescue is the deblur workflow's job (focused or chained); other workflows send the backend off, as the batch builder does.
    blur_rescue_enabled: deblur,
    blur_backend: deblur ? (configuredBlur === 'off' ? 'auto' : configuredBlur) : 'off',
    upscale_enabled: isStageEnabled(queue, 'upscale'),
    upscale_model_id: upscale.model_id,
    scale_factor: factor ?? undefined,
    reference_face_path: faceActive ? faceIdentity.reference_face_path ?? null : null,
    face_fidelity: faceIdentity.fidelity,
    lora_modules: queue.loraModules.filter((module) => module.enabled && module.path).map((module) => ({ ...module })),
  }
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
  if (kind === 'queue' && media.mediaKind === 'image') {
    return { ok: false, message: 'Still images run with Restore Now; they cannot be queued.' }
  }
  // Browser-only paths exist only in this window; Core must copy them before a run can read them.
  const unstaged = (kind === 'now' ? [media] : stageStore.getState().mediaBin.filter((item) => item.mediaKind === 'video'))
    .some((item) => isBrowserOnlyPath(item.path))
  if (unstaged) {
    return { ok: false, message: 'Nirmal Core has not copied the browser-picked clip yet. Wait for it to stage, then try again.' }
  }

  const config = { baseUrl, token: connection.sessionToken, ...(fetchImpl ? { fetchImpl } : {}) }
  const accepted = licenseAccepted()
  const queue = queueStore.getState()
  const face = queue.faceIdentity

  // A still image has no reference frame, so identity lock there needs a reference image file.
  if (media.mediaKind === 'image' && face.face_identity_lock_enabled && !face.reference_face_path) {
    return { ok: false, message: 'Identity lock on an image needs a reference face image. Choose one in Face & LoRA.' }
  }

  const recorded = await pushLicenseChoice(baseUrl, { Authorization: `Bearer ${connection.sessionToken}` }, fetchImpl ?? fetch)
  // Core must hold the license choice before it runs a non-commercial model; otherwise the run could be refused or mis-recorded.
  if (!recorded && requiresNonCommercialLicense(queue)) {
    return { ok: false, message: 'Nirmal Core did not record the non-commercial license choice, so nothing was started. Check the connection and try again.' }
  }

  if (media.mediaKind === 'image') {
    // A target size needs the image's own size to resolve to a factor; without it Core would upscale 2x instead.
    if (isStageEnabled(queue, 'upscale') && queue.upscale.scale.kind === 'target' && resolveUpscaleFactor(queue.upscale.scale, media) === null) {
      return { ok: false, message: 'The upscale target needs this image\'s dimensions, which are not known yet. Pick a scale factor instead.' }
    }
    // The detector threshold follows the sensitivity the batch run uses, so a still and a video match at the same setting.
    const body: StillImageRestoreBody = {
      input_path: media.path,
      output_path: stillOutputPath(queue.output.output_root, media.name),
      performance_mode: queue.performanceMode,
      // General restoration is the de-mosaic pass: a chained de-mosaic stage keeps it on, and it stays off otherwise.
      restore_general_enabled: isStageEnabled(queue, 'demosaic') && (queue.restoration.restore_general_enabled ?? true),
      face_enhancement_enabled: face.face_enhancement_enabled,
      face_backend: face.face_backend,
      face_identity_lock_enabled: face.face_identity_lock_enabled,
      allow_non_commercial_identity_models: face.allow_non_commercial_identity_models === true,
      output_format: 'lossless',
      // The crop frame is the region to restore; the still route takes it as roi_box.
      roi_box: cropCornersToRoiBox(stageStore.getState().cropBox),
      detect_threshold: STILL_DETECT_THRESHOLD[queue.sensitivity],
      ...stillImageSettings(queue, media),
    }
    const result = await restoreStillImageV2(config, body)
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
