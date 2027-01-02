/** Pure deck logic: specialist catalog, build context, preflight checks, and the license-choice hook. */
import { useEffect, useState } from 'react'
import type { PreflightCheck } from '../components/upscale/types.ts'
import { validateLocalOutputFilePath } from '../components/upscale/outputPathValidation.ts'
import type { CoreConnection } from '../lib/coreClient.ts'
import { LICENSE_CHANGE_EVENT, licenseAccepted } from '../lib/licenseAcceptance.ts'
import { isNormalizedRoiBox, validateCreateJobRequest } from '../lib/upscaleApiV2.ts'
import type { PickerResult } from '../lib/upscalePicker.ts'
import type { MediaBinItem } from '../contracts/opticalStudioContract.ts'
import type { WorkflowMode } from '../scene/themes.ts'
import { isBrowserOnlyPath } from '../stage/browserStaging.ts'
import {
  buildJobRequestFrom,
  frameScopeOf,
  isStageEnabled,
  propagationFrameRange,
  resolveUpscaleFactor,
  resolveUpscaleMode,
  type QueueStoreState,
  type V2BuildContext,
} from '../stores/queueStore.ts'
import { stageStore } from '../stores/stageStore.ts'
import { useThemeStore } from '../stores/themeStore.ts'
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

/**
 * Joins a folder and a file name with one separator. Folders may mix `/` and `\` (a pasted path, or one
 * typed by hand); the result uses `\` for Windows drive paths and `/` for POSIX roots. A leading UNC
 * prefix is kept intact so the validator still rejects it rather than reading it as a local path.
 */
export const joinPath = (root: string, name: string): string => {
  const isWindows = /^[a-z]:/i.test(root) || root.includes('\\')
  const separator = isWindows ? '\\' : '/'
  const uncPrefix = root.match(/^\\\\/)?.[0] ?? ''
  const body = root.slice(uncPrefix.length).replace(/[\\/]+/g, separator).replace(/[\\/]+$/, '')
  return `${uncPrefix}${body}${separator}${name}`
}

/** Roving-focus target for a tab-list key press (arrows wrap, Home/End jump), or null for keys it ignores. */
export function tabStepTarget(key: string, index: number, count: number): number | null {
  if (count <= 0) return null
  if (key === 'ArrowRight') return (index + 1) % count
  if (key === 'ArrowLeft') return (index - 1 + count) % count
  if (key === 'Home') return 0
  if (key === 'End') return count - 1
  return null
}

/** Names the reason a folder or file picker returned no usable path. */
export function pickerFailureMessage(result: Pick<PickerResult, 'status' | 'message'>): string {
  if (result.message) return result.message
  return result.status === 'selected' ? 'The picker did not return a path.' : 'The picker is unavailable.'
}

/** Converts the stage crop frame's normalized corners `[x0, y0, x1, y1]` to the `[x, y, width, height]` wire form. */
export function cropCornersToRoiBox(corners: readonly [number, number, number, number] | null): [number, number, number, number] | null {
  if (!corners) return null
  const clamp = (value: number) => Math.min(1, Math.max(0, value))
  const x = clamp(Math.min(corners[0], corners[2]))
  const y = clamp(Math.min(corners[1], corners[3]))
  const width = clamp(Math.max(corners[0], corners[2])) - x
  const height = clamp(Math.max(corners[1], corners[3])) - y
  const box: [number, number, number, number] = [x, y, width, height]
  return isNormalizedRoiBox(box) ? box : null
}

/**
 * The primary button's verb. It follows the route the run resolves to, so a chained restore or upscale that
 * replaces Convert is named for what runs. Plain Convert and Subtitles keep the focused stage's label.
 */
export function ctaLabel(workflowMode: WorkflowMode, mode: ReturnType<typeof resolveUpscaleMode>): string {
  const fallback = workflowMode === 'convert_subtitles' ? 'Convert Now' : workflowMode === 'upscale' ? 'Upscale Now' : 'Restore Now'
  if (mode === null || mode.startsWith('convert') || mode === 'subtitle_only') return fallback
  if (mode.startsWith('restore')) return mode.includes('upscale') ? 'Restore & Upscale Now' : 'Restore Now'
  if (mode.startsWith('upscale')) return 'Upscale Now'
  return fallback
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

/** The stage fields a build reads. A component can pass its own subscribed snapshot so it re-renders with them. */
export type StageBuildInputs = Pick<ReturnType<typeof stageStore.getState>, 'manualStrokes' | 'propagateMode' | 'cropBox'>

/**
 * Reads the build inputs once at submit or check time, so the deck never subscribes to the playhead.
 * The crop frame's corners become the `[x, y, width, height]` roi_box that Core accepts on restoration settings.
 */
export function readBuildContext(
  licenseAcceptedNow: boolean,
  stage: StageBuildInputs = stageStore.getState(),
): V2BuildContext {
  const timeline = timelineStore.getState()
  const { totalFrames, trimInFrame, trimOutFrame, spans } = timeline
  return {
    manualStrokes: stage.manualStrokes,
    propagateMode: stage.propagateMode,
    spanFrames: propagationFrameRange(timeline),
    licenseAccepted: licenseAcceptedNow,
    cropBox: cropCornersToRoiBox(stage.cropBox),
    timeline: { totalFrames, trimInFrame, trimOutFrame, spans },
  }
}

/**
 * The license choice lives in storage, and the Model Hub writes it. The deck re-reads it on cross-tab
 * storage events, on the same-tab change event the Model Hub dispatches, and whenever the Model Hub opens or closes.
 */
export function useLicenseAccepted(): boolean {
  const [accepted, setAccepted] = useState(() => licenseAccepted())
  const modelHubOpen = useThemeStore((state) => state.modelHubOpen)
  useEffect(() => {
    const refresh = () => setAccepted(licenseAccepted())
    refresh()
    window.addEventListener('storage', refresh)
    window.addEventListener(LICENSE_CHANGE_EVENT, refresh)
    return () => {
      window.removeEventListener('storage', refresh)
      window.removeEventListener(LICENSE_CHANGE_EVENT, refresh)
    }
  }, [modelHubOpen])
  return accepted
}

export interface DeckCheckInput {
  connection: CoreConnection
  queue: QueueStoreState
  activeMedia: MediaBinItem | null
  context: V2BuildContext
  /** True when timeline span toggles or trim handles differ from "process everything". */
  timelineEdited: boolean
  /** Bin clips checked for browser-only paths before a queue run; defaults to the live bin. */
  mediaBin?: readonly MediaBinItem[]
}

export function buildDeckChecks({
  connection, queue, activeMedia, context, timelineEdited, mediaBin = stageStore.getState().mediaBin,
}: DeckCheckInput): PreflightCheck[] {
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
  // A browser-picked file runs only after Core copies it; say so here instead of failing after the click.
  if (activeMedia && isBrowserOnlyPath(activeMedia.path)) {
    add('staging', 'Source staging', 'blocked', 'Nirmal Core has not copied this browser-picked file yet. It stages automatically once Core connects.')
  }
  const queuedUnstaged = mediaBin.filter((item) => item.id !== activeMedia?.id && item.mediaKind === 'video' && isBrowserOnlyPath(item.path))
  if (queuedUnstaged.length > 0) {
    add('queue-staging', 'Queued clips', 'warning', `${queuedUnstaged.length} browser-picked clip(s) are still waiting for Core; Add to Queue stays blocked until they stage.`)
  }

  const rootProblem = checkOutputRoot(queue.output.output_root)
  add('output-root', 'Output folder', rootProblem ? 'blocked' : 'ready', rootProblem ?? queue.output.output_root)

  if (!mode) add('mode', 'Workflow', 'blocked', 'Enable format conversion or subtitles.')
  // Convert has no combined route: a chained restoration or upscale carries its settings, so the output uses the Convert codec.
  if (queue.workflowMode === 'convert_subtitles' && queue.convertEnabled
    && (queue.chainDemosaic || queue.chainDeblur || queue.chainUpscale)) {
    add('convert-chain', 'Convert', 'warning', 'Convert settings ride the chained run, so the output uses the Convert codec. Unchain the other stages to convert alone.')
  }

  if (still) {
    if (mode !== 'restore_only') {
      add('still-mode', 'Still image', 'blocked', 'The still-image route only restores; turn off upscale, subtitles and conversion.')
    } else if (queue.coverageMode !== 'auto_spans') {
      add('still-coverage', 'Still image', 'blocked', 'The still-image route supports Auto Spans coverage only.')
    } else {
      add('still-route', 'Still image', 'warning', 'Still images run one restore pass with the chosen model; upscale, subtitles, and conversion are off.')
    }
    if (queue.faceIdentity.face_identity_lock_enabled && !queue.faceIdentity.reference_face_path) {
      add('still-identity-reference', 'Face identity', 'blocked', 'Identity lock on an image needs a reference face image.')
    }
    if (isStageEnabled(queue, 'upscale') && queue.upscale.scale.kind === 'target' && resolveUpscaleFactor(queue.upscale.scale, activeMedia) === null) {
      add('still-scale', 'Upscale target', 'blocked', 'The target size needs this image\'s dimensions, which are not known yet. Pick a scale factor instead.')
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
    if (adapters.some((module) => !(module.strength > 0 && module.strength <= 2))) {
      add('lora-strength', 'LoRA', 'blocked', 'Enabled adapters require a strength above 0.00 up to 2.00.')
    }
    if (queue.restoration.model_id !== LTX_MODEL_ID) add('lora-model', 'LoRA', 'warning', 'Adapters apply to Kiyo LTX only.')
  }
  if (timelineEdited && !still) {
    // Restoration carries trim and exclusions in its request; upscale and convert never send restoration settings.
    const scope = frameScopeOf(context.timeline)
    const forwarded = scope.trim !== null || scope.excluded.length > 0
    if (restoring && forwarded) {
      add('timeline', 'Timeline edits', 'ready', 'Trim and excluded spans are sent with the restoration request.')
    } else if (restoring) {
      add('timeline', 'Timeline edits', 'warning', 'The timeline edits are not part of this restoration request; the whole file is processed.')
    } else {
      add('timeline', 'Timeline edits', 'warning', 'Full-clip upscale and convert process the whole source file; trim and span exclusions are not sent.')
    }
  }

  // Reuse the API client's own validation so the deck and the request never disagree.
  if (mode && activeMedia && !still && !rootProblem) {
    const request = buildJobRequestFrom(queue, activeMedia.path, context)
    const errors = request ? validateCreateJobRequest(request) : []
    errors.slice(0, 4).forEach((error, index) => add(`request-${index}`, 'Request', 'blocked', error.message))
  }
  return checks
}
