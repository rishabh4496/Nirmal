/** Pure deck logic: specialist catalog, build context, and preflight checks. */
import type { PreflightCheck } from '../components/upscale/types.ts'
import { validateLocalOutputFilePath } from '../components/upscale/outputPathValidation.ts'
import type { CoreConnection } from '../lib/coreClient.ts'
import { validateCreateJobRequest } from '../lib/upscaleApiV2.ts'
import type { MediaBinItem } from '../contracts/opticalStudioContract.ts'
import { buildJobRequestFrom, resolveUpscaleMode, type QueueStoreState, type V2BuildContext } from '../stores/queueStore.ts'
import { stageStore } from '../stores/stageStore.ts'
import { timelineStore } from '../stores/timelineStore.ts'

export const LTX_MODEL_ID = 'kiyo-ltx-v1.2'

export type SpecialistSlot = 'restoration' | 'blur' | 'upscale'

export interface SpecialistCard {
  /** Value written into the request (model id, or blur backend name). */
  id: string
  /** Model Hub catalog id, used only to look up install status. */
  hubId: string
  slot: SpecialistSlot
  label: string
  detail: string
  licensed?: boolean
}

export const SPECIALIST_CARDS: readonly SpecialistCard[] = [
  { id: 'kiyo-v4', hubId: 'kiyo-v4', slot: 'restoration', label: 'Kiyo v4', detail: 'BasicVSR++ temporal de-mosaic, fast' },
  { id: LTX_MODEL_ID, hubId: LTX_MODEL_ID, slot: 'restoration', label: 'Kiyo LTX v1.2', detail: 'Diffusion de-mosaic, non-commercial license', licensed: true },
  { id: 'restormer_defocus', hubId: 'restormer-defocus', slot: 'blur', label: 'Restormer Defocus', detail: 'Out-of-focus and frosted blur' },
  { id: 'restormer_motion', hubId: 'restormer-motion', slot: 'blur', label: 'Restormer Motion', detail: 'Camera and subject motion blur' },
  { id: 'fast.span', hubId: 'fast.span', slot: 'upscale', label: '4x SPAN', detail: 'Fastest upscaler' },
  { id: 'fast.realplksr', hubId: 'fast.realplksr', slot: 'upscale', label: '4x RealPLKSR', detail: 'Web and compressed sources' },
  { id: 'fast.realesrgan-x4plus', hubId: 'fast.realesrgan-x4plus', slot: 'upscale', label: '4x Real-ESRGAN', detail: 'General detail synthesis' },
]

export type InstallState = 'ready' | 'installed' | 'missing' | 'unknown'

export function parseHubStatuses(payload: unknown): Record<string, InstallState> {
  const result: Record<string, InstallState> = {}
  if (typeof payload !== 'object' || payload === null) return result
  const record = payload as Record<string, unknown>
  for (const key of ['items', 'models', 'specialists']) {
    const list = record[key]
    if (!Array.isArray(list)) continue
    for (const entry of list as Array<Record<string, unknown> | null>) {
      if (!entry || typeof entry.model_id !== 'string') continue
      result[entry.model_id] = entry.ready === true ? 'ready' : entry.installed === true ? 'installed' : 'missing'
    }
  }
  return result
}

const joinPath = (root: string, name: string): string => {
  const separator = root.startsWith('/') ? '/' : '\\'
  return `${root.replace(/[\\/]+$/, '')}${separator}${name}`
}

/** Returns a reason when the output folder cannot be used, otherwise null. */
export function checkOutputRoot(root: string): string | null {
  if (!root) return 'Choose an output folder.'
  const result = validateLocalOutputFilePath(joinPath(root, 'nirmal-preflight.mp4'), {
    allowedRoot: root,
    requireAllowedRoot: true,
  })
  return result.valid ? null : result.reason
}

export function stillOutputPath(root: string, inputName: string): string {
  const stem = inputName.replace(/\.[^.\\/]+$/, '') || 'image'
  return joinPath(root, `${stem}_restored.png`)
}

/** Reads the stores once at submit/check time so the deck never subscribes to the playhead. */
export function readBuildContext(licenseAccepted: boolean): V2BuildContext {
  const { manualStrokes, propagateMode } = stageStore.getState()
  const { totalFrames, trimInFrame, trimOutFrame, spans, selectedSpanId } = timelineStore.getState()
  const selected = spans.find((span) => span.spanId === selectedSpanId)
  const spanFrames: [number, number] | null = totalFrames <= 0
    ? null
    : selected ? [selected.startFrame, Math.min(selected.endFrame, totalFrames - 1)] : [trimInFrame, trimOutFrame]
  return { manualStrokes, propagateMode, spanFrames, licenseAccepted }
}

export interface DeckCheckInput {
  connection: CoreConnection
  queue: QueueStoreState
  activeMedia: MediaBinItem | null
  context: V2BuildContext
  /** True when timeline span toggles or trim handles differ from "process everything". */
  timelineEdited: boolean
}

export function buildDeckChecks({ connection, queue, activeMedia, context, timelineEdited }: DeckCheckInput): PreflightCheck[] {
  const checks: PreflightCheck[] = []
  const add = (id: string, label: string, status: PreflightCheck['status'], detail: string) => {
    checks.push({ id, label, status, detail })
  }
  const mode = resolveUpscaleMode(queue)
  const restoring = mode?.startsWith('restore') === true
  const still = activeMedia?.mediaKind === 'image'

  add('core', 'Nirmal Core', connection.connected ? 'ready' : 'blocked',
    connection.connected ? 'Connected.' : connection.statusMessage)
  add('source', 'Source', activeMedia ? 'ready' : 'blocked', activeMedia ? activeMedia.name : 'Add a video or image.')

  const rootProblem = checkOutputRoot(queue.output.output_root)
  add('output-root', 'Output folder', rootProblem ? 'blocked' : 'ready', rootProblem ?? queue.output.output_root)

  if (!mode) add('mode', 'Workflow', 'blocked', 'Enable format conversion or subtitles.')

  if (still) {
    if (mode !== 'restore_only') {
      add('still-mode', 'Still image', 'blocked', 'The still-image route only restores; turn off upscale, subtitles and conversion.')
    } else if (queue.coverageMode !== 'auto_spans') {
      add('still-coverage', 'Still image', 'blocked', 'The still-image route supports Auto Spans coverage only.')
    } else {
      add('still-route', 'Still image', 'warning', 'Specialist model, LoRA and reference selections are not sent for images.')
    }
  }

  // Same rule as Core: Turbo swaps in Kiyo v4 unless an adapter forces the LTX worker.
  if (restoring && queue.restoration.model_id === LTX_MODEL_ID) {
    const usesLtx = queue.performanceMode !== 'turbo_trt' || queue.loraModules.some((module) => module.enabled)
    if (usesLtx && !context.licenseAccepted) {
      add('license', 'Model license', 'blocked', 'Accept the Kiyo LTX license in the Model Hub, or pick Kiyo v4.')
    } else if (!usesLtx) {
      add('turbo-model', 'Restoration model', 'warning', 'Turbo runs Kiyo v4 in place of Kiyo LTX.')
    }
  }
  if (restoring && queue.coverageMode === 'manual_brush' && !still) {
    if (context.manualStrokes.every((stroke) => stroke.erase)) {
      add('brush', 'Manual brush', 'blocked', 'Paint at least one region on the stage.')
    }
    if (context.propagateMode === 'optical_flow') {
      add('propagate', 'Span propagation', 'blocked', 'Optical flow is not available in this worker build; use None or Box tracking.')
    }
  }
  const face = queue.faceIdentity
  if (restoring && face.face_identity_lock_enabled) {
    if (!face.allow_non_commercial_identity_models) {
      add('identity-consent', 'Face identity', 'blocked', 'Identity lock needs the non-commercial model opt-in.')
    } else if (!face.reference_face_path && face.reference_frame_index == null) {
      add('identity-reference', 'Face identity', 'warning', 'No reference face or frame selected.')
    }
  }
  const adapters = queue.loraModules.filter((module) => module.enabled)
  if (restoring && adapters.length > 0) {
    if (adapters.length > 1) add('lora-count', 'LoRA', 'blocked', 'The local worker loads one adapter at a time.')
    if (adapters.some((module) => module.strength !== 1)) {
      add('lora-strength', 'LoRA', 'blocked', 'The local worker applies adapters at strength 1.00 only.')
    }
    if (queue.restoration.model_id !== LTX_MODEL_ID) add('lora-model', 'LoRA', 'warning', 'Adapters apply to Kiyo LTX only.')
  }
  if (timelineEdited && !still) {
    add('timeline', 'Timeline edits', 'warning', 'Span exclusions and trim are preview-only; the job processes the whole file.')
  }

  // Reuse the API client's own validation so the deck and the request never disagree.
  if (mode && activeMedia && !still && !rootProblem) {
    const request = buildJobRequestFrom(queue, activeMedia.path, context)
    const errors = request ? validateCreateJobRequest(request) : []
    errors.slice(0, 4).forEach((error, index) => add(`request-${index}`, 'Request', 'blocked', error.message))
  }
  return checks
}
