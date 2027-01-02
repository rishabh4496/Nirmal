import {
  createDefaultConvertSettings,
  createDefaultOutputSettings,
  createDefaultSubtitleWorkflowSettings,
  createDefaultUpscaleSettings,
  type BatchItemView,
  type BatchSummaryView,
} from '../components/upscale/types.ts'
import { toSubtitleWireSettings } from '../components/upscale/subtitleWorkflow.ts'
import {
  DEFAULT_RESTORATION_SETTINGS_V2,
  type CreateBatchRequest,
  type CreateJobRequest,
  type RestorationSettingsSubset,
  type UpscaleMode,
  type UpscaleSource,
} from '../lib/upscaleApiV2.ts'
import type {
  BottomDrawerId,
  OvernightModeConfig,
  QueueWorkspaceState,
  SensitivityLevel,
} from '../contracts/opticalStudioContract.ts'
import type {
  CoverageMode,
  FaceIdentityPayload,
  LoraModulePayload,
  ManualBrushStroke,
  SpliceMode,
} from '../lib/telemetry_types.ts'
import type { WorkflowMode } from '../scene/themes.ts'
import { createTransientStore, useTransientSelector, type EqualityFn } from './stageStore.ts'
import type { TimelineStoreState } from './timelineStore.ts'

/** Contract state plus the chaining toggles and countdown the deck and drawer need. */
export interface QueueStoreState extends QueueWorkspaceState {
  /** Secondary pipeline stages chained beside the focused `workflowMode`. */
  chainDemosaic: boolean
  chainDeblur: boolean
  chainUpscale: boolean
  chainSubtitles: boolean
  convertEnabled: boolean
  subtitlesEnabled: boolean
  overnightRemainingSeconds: number | null
}

export type PerformanceMode = QueueStoreState['performanceMode']

/** Preferences' default performance mode; read on load and whenever settings reset. */
export const DEFAULT_PERFORMANCE_MODE_KEY = 'nirmal.defaultPerformanceMode.v1'
const PERFORMANCE_MODES: readonly PerformanceMode[] = ['turbo_trt', 'balanced', 'cinema']
const isPerformanceMode = (value: unknown): value is PerformanceMode => PERFORMANCE_MODES.includes(value as PerformanceMode)

export function readDefaultPerformanceMode(): PerformanceMode {
  try {
    const stored = globalThis.localStorage?.getItem(DEFAULT_PERFORMANCE_MODE_KEY)
    return isPerformanceMode(stored) ? stored : 'balanced'
  } catch {
    return 'balanced'
  }
}

export const INITIAL_QUEUE_STATE: QueueStoreState = {
  workflowMode: 'demosaic',
  coverageMode: 'auto_spans',
  sensitivity: 'balanced',
  spliceMode: 'smart_gop',
  performanceMode: readDefaultPerformanceMode(),
  strictAutoRevert: false,
  restoration: { ...DEFAULT_RESTORATION_SETTINGS_V2 },
  faceIdentity: {
    face_enhancement_enabled: false,
    face_backend: 'gfpgan',
    face_identity_lock_enabled: false,
    fidelity: 0.7,
  },
  loraModules: [],
  upscale: createDefaultUpscaleSettings(),
  subtitle: createDefaultSubtitleWorkflowSettings(),
  convert: createDefaultConvertSettings(),
  output: { ...createDefaultOutputSettings(), splice_mode: 'smart_gop' },
  batches: [],
  overnight: { enabled: false, postQueueAction: 'none', countdownSeconds: 30 },
  activeBottomDrawer: 'none',
  chainDemosaic: false,
  chainDeblur: false,
  chainUpscale: false,
  chainSubtitles: false,
  convertEnabled: true,
  subtitlesEnabled: false,
  overnightRemainingSeconds: null,
}

export const queueStore = createTransientStore<QueueStoreState>(INITIAL_QUEUE_STATE)

export function useQueueStore<U = QueueStoreState>(
  selector: (state: QueueStoreState) => U = (s) => s as unknown as U,
  isEqual?: EqualityFn<U>,
): U {
  return useTransientSelector(queueStore, selector, isEqual)
}

export type QuickPresetId = 'fast_clean' | 'balanced_studio' | 'cinema_archival'

export const QUICK_PRESETS = [
  {
    id: 'fast_clean', label: 'Fast Clean', detail: 'kiyo-v4 · SPAN · Turbo',
    performanceMode: 'turbo_trt', sensitivity: 'balanced', restorationModelId: 'kiyo-v4',
    upscaleModelId: 'fast.span', qualityPreset: 'fast', outputQuality: 'same_as_source',
  },
  {
    id: 'balanced_studio', label: 'Balanced Studio', detail: 'LTX · RealPLKSR',
    performanceMode: 'balanced', sensitivity: 'balanced', restorationModelId: 'kiyo-ltx-v1.2',
    upscaleModelId: 'fast.realplksr', qualityPreset: 'balanced', outputQuality: 'same_as_source',
  },
  {
    id: 'cinema_archival', label: 'Cinema Archival', detail: 'LTX · x4plus · Higher quality',
    performanceMode: 'cinema', sensitivity: 'aggressive', restorationModelId: 'kiyo-ltx-v1.2',
    upscaleModelId: 'fast.realesrgan-x4plus', qualityPreset: 'detail', outputQuality: 'higher',
  },
] as const

export function matchQuickPreset(state: QueueStoreState): QuickPresetId | null {
  return QUICK_PRESETS.find((preset) => (
    preset.performanceMode === state.performanceMode
    && preset.sensitivity === state.sensitivity
    && preset.restorationModelId === state.restoration.model_id
    && preset.upscaleModelId === state.upscale.model_id
  ))?.id ?? null
}

/** Artifact families the deblur workflow restricts auto-detected spans to. */
export const DEBLUR_ARTIFACT_TYPES = ['localized_censor_blur', 'motion_blur', 'frosted_glass_blur']

/** API v2 has only normal/high detector sensitivity; the area floor separates low from balanced. */
const MINIMUM_AREA_PERCENT: Record<SensitivityLevel, number> = { low: 4, balanced: 2, aggressive: 0.5 }

export interface V2BuildContext {
  manualStrokes: readonly ManualBrushStroke[]
  propagateMode: 'none' | 'bbox_track' | 'optical_flow'
  /** Inclusive frame range bbox-tracked strokes propagate across. */
  spanFrames: [number, number] | null
  licenseAccepted: boolean
  /** Normalized `[x, y, width, height]` region of interest from the stage crop frame, or null for the full frame. */
  cropBox?: [number, number, number, number] | null
  /** Timeline trim and span exclusions; omitted or null means the whole source is processed. */
  timeline?: TimelineTrimInput | null
}

export type TimelineTrimInput = Pick<TimelineStoreState, 'totalFrames' | 'trimInFrame' | 'trimOutFrame' | 'spans'>

/** Active trim (inclusive `[in, out]`) and excluded spans, as the restoration request would send them. */
export function frameScopeOf(timeline: TimelineTrimInput | null | undefined): {
  trim: [number, number] | null
  excluded: Array<[number, number]>
} {
  if (!timeline) return { trim: null, excluded: [] }
  const { totalFrames, trimInFrame, trimOutFrame, spans } = timeline
  const trimmed = trimInFrame > 0 || (totalFrames > 0 && trimOutFrame < totalFrames - 1)
  return {
    trim: trimmed ? [trimInFrame, Math.max(trimInFrame, trimOutFrame)] : null,
    excluded: spans.filter((span) => !span.included).map((span): [number, number] => [span.startFrame, span.endFrame]),
  }
}

/**
 * The frame range a stroke propagates over, shared by the batch run and Instant Frame preview so both cover the same
 * frames: the selected span when one is selected, otherwise the trim bounds. Null when the clip has no frames.
 */
export function propagationFrameRange(
  timeline: Pick<TimelineStoreState, 'totalFrames' | 'trimInFrame' | 'trimOutFrame' | 'spans' | 'selectedSpanId'>,
): [number, number] | null {
  if (timeline.totalFrames <= 0) return null
  const selected = timeline.spans.find((span) => span.spanId === timeline.selectedSpanId)
  return selected
    ? [selected.startFrame, Math.min(selected.endFrame, timeline.totalFrames - 1)]
    : [timeline.trimInFrame, timeline.trimOutFrame]
}

/**
 * The scale factor a still-image or Instant Frame run sends. A target size resolves against the clip's own
 * dimensions and is clamped to the 1x–4x range the API accepts. Null when a target's source size is unknown,
 * so the caller blocks the run rather than letting Core fall back to its default 2x.
 */
export function resolveUpscaleFactor(
  scale: { kind: 'factor'; value: number } | { kind: 'target'; width: number; height: number },
  source: { width: number; height: number } | null | undefined,
): number | null {
  if (scale.kind === 'factor') return scale.value
  if (!source || !(source.width > 0) || !(source.height > 0)) return null
  const fit = Math.min(scale.width / source.width, scale.height / source.height)
  return Math.min(4, Math.max(1, fit))
}

/** Pipeline stages in execution order. The focused `workflowMode` and the chain flags both count. */
export const PIPELINE_STAGES: readonly WorkflowMode[] = ['demosaic', 'deblur', 'upscale', 'convert_subtitles']

type StageChainKey = 'chainDemosaic' | 'chainDeblur' | 'chainUpscale' | 'chainSubtitles'
const STAGE_CHAIN_KEY: Readonly<Record<WorkflowMode, StageChainKey>> = {
  demosaic: 'chainDemosaic',
  deblur: 'chainDeblur',
  upscale: 'chainUpscale',
  convert_subtitles: 'chainSubtitles',
}

/** True when `mode` is the focused stage or chained beside it. Convert & Subtitles counts as Subtitles. */
export function isStageEnabled(state: QueueStoreState, mode: WorkflowMode): boolean {
  return state.workflowMode === mode || state[STAGE_CHAIN_KEY[mode]]
}

/** Every enabled stage, in pipeline order. */
export function getActiveStages(state: QueueStoreState): WorkflowMode[] {
  return PIPELINE_STAGES.filter((mode) => isStageEnabled(state, mode))
}

export function resolveUpscaleMode(state: QueueStoreState): UpscaleMode | null {
  const restoring = state.chainDemosaic || state.chainDeblur
  if (state.workflowMode === 'convert_subtitles') {
    // A chained restoration or upscale replaces the convert route; the API has no combined convert mode.
    if (restoring || state.chainUpscale) {
      const chained = restoring ? (state.chainUpscale ? 'restore_then_upscale' : 'restore_only') : 'upscale_only'
      return state.subtitlesEnabled || state.chainSubtitles ? `${chained}_and_subtitle` : chained
    }
    if (state.convertEnabled) return state.subtitlesEnabled ? 'convert_and_subtitle' : 'convert_only'
    return state.subtitlesEnabled ? 'subtitle_only' : null
  }
  const base = state.workflowMode === 'upscale'
    ? (restoring ? 'restore_then_upscale' : 'upscale_only')
    : state.chainUpscale ? 'restore_then_upscale' : 'restore_only'
  return state.chainSubtitles ? `${base}_and_subtitle` : base
}

/** Trim and exclusions are sent only while active, so a full-clip request stays byte-identical. */
function frameScopeFields(timeline: TimelineTrimInput | null | undefined): Pick<RestorationSettingsSubset, 'trim_range_frames' | 'excluded_frame_ranges'> {
  const { trim, excluded } = frameScopeOf(timeline)
  return {
    ...(trim ? { trim_range_frames: trim } : {}),
    ...(excluded.length > 0 ? { excluded_frame_ranges: excluded } : {}),
  }
}

export function buildRestorationSettings(state: QueueStoreState, context: V2BuildContext): RestorationSettingsSubset {
  const { restoration, faceIdentity, coverageMode, sensitivity, workflowMode } = state
  const faceActive = faceIdentity.face_enhancement_enabled || faceIdentity.face_identity_lock_enabled
  const referencePath = faceActive ? faceIdentity.reference_face_path ?? null : null
  const propagate = context.propagateMode
  const strokes = coverageMode !== 'manual_brush' ? [] : context.manualStrokes.map((stroke) => {
    const span = propagate === 'none' ? null : context.spanFrames
    return {
      ...stroke,
      propagate_mode: propagate,
      start_frame: span ? span[0] : null,
      end_frame: span ? span[1] : null,
    }
  })
  const demosaicOn = workflowMode === 'demosaic' || state.chainDemosaic
  const deblurOn = workflowMode === 'deblur' || state.chainDeblur
  const detector = sensitivity === 'aggressive' ? 'high' : 'normal'
  const cropBox = context.cropBox ?? null
  return {
    ...restoration,
    sensitivity: detector,
    prior_demosaic_sensitivity: detector,
    minimum_area_percent: MINIMUM_AREA_PERCENT[sensitivity],
    // Manual/full-frame spans are mosaic-kind in the executor; a blur filter would drop them all.
    // De-mosaic and deblur together process every span kind, so the artifact filter stays open.
    selected_artifact_types: coverageMode !== 'auto_spans'
      ? null
      : demosaicOn && deblurOn ? null
      : deblurOn ? [...DEBLUR_ARTIFACT_TYPES] : restoration.selected_artifact_types ?? null,
    // Only a deblur pass runs a blur backend; a blur choice left over from deblur must not reach de-mosaic-only jobs.
    blur_backend: deblurOn ? (restoration.blur_backend === 'off' || restoration.blur_backend === undefined ? 'auto' : restoration.blur_backend) : 'off',
    ...(cropBox ? { roi_box: cropBox } : {}),
    ...frameScopeFields(context.timeline),
    coverage_mode: coverageMode,
    full_frame: coverageMode === 'full_frame',
    manual_strokes: strokes,
    face_enhancement_enabled: faceIdentity.face_enhancement_enabled,
    face_backend: faceIdentity.face_backend,
    face_identity_lock_enabled: faceIdentity.face_identity_lock_enabled,
    allow_non_commercial_identity_models: faceIdentity.allow_non_commercial_identity_models === true,
    reference_face_path: referencePath,
    reference_frame_index: faceActive && !referencePath ? faceIdentity.reference_frame_index ?? null : null,
    face_fidelity: faceIdentity.fidelity,
    lora_modules: state.loraModules.map((module) => ({ ...module })),
    strict_auto_revert: state.strictAutoRevert,
    non_commercial_accepted: context.licenseAccepted,
  }
}

function buildSharedRequest(state: QueueStoreState, mode: UpscaleMode, context: V2BuildContext) {
  const converting = mode === 'convert_only' || mode === 'convert_and_subtitle'
  // Convert focused beside a chained restoration or upscale: its settings ride that run instead of being dropped.
  const convertChained = !converting && state.workflowMode === 'convert_subtitles' && state.convertEnabled
    && mode !== 'subtitle_only' && (mode.startsWith('restore') || mode.includes('upscale'))
  const carriesConvert = converting || convertChained
  return {
    mode,
    performance_mode: state.performanceMode,
    restoration_settings: mode.startsWith('restore') ? buildRestorationSettings(state, context) : null,
    upscale: mode.startsWith('upscale') || mode.startsWith('restore_then_upscale') ? state.upscale : null,
    subtitle: mode.includes('subtitle') ? toSubtitleWireSettings(state.subtitle) : null,
    convert: carriesConvert ? state.convert : null,
    output: {
      ...state.output,
      splice_mode: state.spliceMode,
      codec: carriesConvert ? state.convert.codec : state.output.codec,
    },
  }
}

export function buildJobRequestFrom(
  state: QueueStoreState,
  sourcePath: string,
  context: V2BuildContext,
): CreateJobRequest | null {
  const mode = resolveUpscaleMode(state)
  if (!mode) return null
  return { source: { kind: 'file', path: sourcePath }, ...buildSharedRequest(state, mode, context) }
}

/** Parts a paused, stopped, or partial job can discard: only verified ready or partial parts are listed. */
export function discardablePartIds(item: BatchItemView): string[] {
  if (item.state !== 'paused' && item.state !== 'stopped' && !item.partial_output) return []
  return (item.parts ?? []).filter((part) => part.state === 'ready' || part.state === 'partial_ready').map((part) => part.part_id)
}

/**
 * Every poll and batch action takes a ticket per batch. A poll lands only while its ticket is the newest
 * for that batch, so a poll started before a Pause/Resume/Stop/Cancel/Discard cannot overwrite newer state.
 */
let batchTicketCounter = 0
const latestBatchTicket = new Map<string, number>()
export function takeBatchTicket(batchId: string): number {
  batchTicketCounter += 1
  latestBatchTicket.set(batchId, batchTicketCounter)
  return batchTicketCounter
}
export const isLatestBatchTicket = (batchId: string, ticket: number): boolean => latestBatchTicket.get(batchId) === ticket

export interface FinishedCounts {
  pending: number
  finished: number
  interrupted: number
}

/** `stopped` is resumable but not running, so it never counts as pending. */
export function countQueueWork(batches: readonly BatchSummaryView[]): FinishedCounts {
  const counts: FinishedCounts = { pending: 0, finished: 0, interrupted: 0 }
  for (const batch of batches) {
    for (const item of batch.items) {
      if (item.state === 'completed' || item.state === 'failed') counts.finished += 1
      else if (item.state === 'stopped' || item.state === 'cancelled') counts.interrupted += 1
      else if (item.state !== 'rejected' && item.state !== 'skipped') counts.pending += 1
    }
  }
  return counts
}

/**
 * The pipeline pills a batch mode answers to. Restoration answers to both De-Mosaic and Deblur, since one run serves
 * either; upscale answers to Upscale; any convert or subtitle route answers to Convert & Subtitles.
 */
export function stagesForBatchMode(mode: UpscaleMode | null | undefined): WorkflowMode[] {
  if (!mode) return []
  const stages: WorkflowMode[] = []
  if (mode.startsWith('restore')) stages.push('demosaic', 'deblur')
  if (mode.includes('upscale')) stages.push('upscale')
  if (mode.startsWith('convert') || mode.startsWith('subtitle') || mode.includes('_and_subtitle')) stages.push('convert_subtitles')
  return stages
}

/** Pending item count per pipeline pill, so each pill shows only the work its own stage queued. */
export function pendingCountsByStage(batches: readonly BatchSummaryView[]): Partial<Record<WorkflowMode, number>> {
  const counts: Partial<Record<WorkflowMode, number>> = {}
  for (const batch of batches) {
    const pending = countQueueWork([batch]).pending
    if (pending === 0) continue
    for (const stage of stagesForBatchMode(batch.mode)) counts[stage] = (counts[stage] ?? 0) + pending
  }
  return counts
}

type ElapsedHandler = (action: OvernightModeConfig['postQueueAction']) => void

let countdownTimer: ReturnType<typeof setInterval> | null = null
let armedBaseline: FinishedCounts | null = null
const elapsedHandlers = new Set<ElapsedHandler>()

function clearCountdownTimer(): void {
  if (countdownTimer !== null) clearInterval(countdownTimer)
  countdownTimer = null
}

const patch = (partial: Partial<QueueStoreState>) => queueStore.setState(partial)
const state = () => queueStore.getState()

export const queueActions = {
  setWorkflowMode(workflowMode: WorkflowMode): void {
    patch({ workflowMode })
  },
  setCoverageMode(coverageMode: CoverageMode): void {
    patch({ coverageMode })
  },
  setSensitivity(sensitivity: SensitivityLevel): void {
    patch({ sensitivity })
  },
  setPerformanceMode(performanceMode: QueueStoreState['performanceMode']): void {
    patch({ performanceMode })
  },
  /** Persists the Preferences default and applies it to the live mode now. */
  setDefaultPerformanceMode(performanceMode: PerformanceMode): void {
    if (!isPerformanceMode(performanceMode)) return
    try {
      globalThis.localStorage?.setItem(DEFAULT_PERFORMANCE_MODE_KEY, performanceMode)
    } catch {
      // Storage is unavailable; the mode still applies for this session.
    }
    patch({ performanceMode })
  },
  setSpliceMode(spliceMode: SpliceMode): void {
    patch({ spliceMode, output: { ...state().output, splice_mode: spliceMode } })
  },
  setStrictAutoRevert(strictAutoRevert: boolean): void {
    patch({ strictAutoRevert })
  },
  setChain(chain: Partial<Pick<QueueStoreState, StageChainKey | 'convertEnabled' | 'subtitlesEnabled'>>): void {
    patch(chain)
  },
  /** A plain pill click focuses that stage. Its chain flag clears, so the active set keeps the same stages. */
  focusStage(mode: WorkflowMode): void {
    const chain: Partial<Pick<QueueStoreState, StageChainKey>> = {}
    chain[STAGE_CHAIN_KEY[mode]] = false
    patch({ workflowMode: mode, ...chain })
  },
  /**
   * Shift/Ctrl+click and the chain chips. A secondary stage flips its flag. Turning off the focused stage hands
   * focus to the next active stage, and the last remaining stage cannot be turned off.
   */
  toggleStageChain(mode: WorkflowMode): void {
    const current = state()
    const key = STAGE_CHAIN_KEY[mode]
    if (current.workflowMode !== mode) {
      patch({ [key]: !current[key] })
      return
    }
    const next = getActiveStages(current).find((stage) => stage !== mode)
    if (!next) return
    const chain: Partial<Pick<QueueStoreState, StageChainKey>> = { [key]: false }
    chain[STAGE_CHAIN_KEY[next]] = false
    patch({ workflowMode: next, ...chain })
  },
  updateRestoration(update: Partial<RestorationSettingsSubset>): void {
    patch({ restoration: { ...state().restoration, ...update } })
  },
  updateUpscale(update: Partial<QueueStoreState['upscale']>): void {
    patch({ upscale: { ...state().upscale, ...update } })
  },
  setSubtitle(subtitle: QueueStoreState['subtitle']): void {
    patch({ subtitle })
  },
  setConvert(convert: QueueStoreState['convert']): void {
    patch({ convert })
  },
  setOutput(output: QueueStoreState['output']): void {
    patch({ output, spliceMode: output.splice_mode ?? state().spliceMode })
  },
  updateFaceIdentity(update: Partial<FaceIdentityPayload>): void {
    patch({ faceIdentity: { ...state().faceIdentity, ...update } })
  },
  /** Adds or replaces by path; multiple adapters and strengths in [0, 2] are supported. */
  addLoraModule(module: LoraModulePayload): void {
    const others = state().loraModules.filter((entry) => entry.path !== module.path)
    const strength = Math.min(2, Math.max(0, module.strength))
    patch({ loraModules: [...others, { ...module, strength }] })
  },
  updateLoraModule(path: string, update: Partial<LoraModulePayload>): void {
    patch({
      loraModules: state().loraModules.map((entry) => {
        if (entry.path === path) {
          const strength = update.strength ?? entry.strength
          return { ...entry, ...update, strength: Math.min(2, Math.max(0, strength)) }
        }
        return entry
      }),
    })
  },
  removeLoraModule(path: string): void {
    patch({ loraModules: state().loraModules.filter((entry) => entry.path !== path) })
  },
  applyQuickPreset(id: QuickPresetId): void {
    const preset = QUICK_PRESETS.find((entry) => entry.id === id)
    if (!preset) return
    const current = state()
    patch({
      performanceMode: preset.performanceMode,
      sensitivity: preset.sensitivity,
      restoration: { ...current.restoration, model_id: preset.restorationModelId },
      upscale: { ...current.upscale, model_id: preset.upscaleModelId, quality_preset: preset.qualityPreset },
      output: { ...current.output, quality: preset.outputQuality },
    })
  },
  setActiveBottomDrawer(activeBottomDrawer: BottomDrawerId): void {
    patch({ activeBottomDrawer })
  },
  setBatches(batches: BatchSummaryView[]): void {
    patch({ batches })
  },
  upsertBatch(batch: BatchSummaryView): void {
    const { batches } = state()
    const exists = batches.some((entry) => entry.batch_id === batch.batch_id)
    patch({
      batches: exists
        ? batches.map((entry) => (entry.batch_id === batch.batch_id ? batch : entry))
        : [batch, ...batches],
    })
  },

  buildJobRequest(sourcePath: string, context: V2BuildContext): CreateJobRequest | null {
    return buildJobRequestFrom(state(), sourcePath, context)
  },
  buildBatchRequest(sources: UpscaleSource[], context: V2BuildContext): CreateBatchRequest | null {
    const mode = resolveUpscaleMode(state())
    if (!mode) return null
    // The timeline belongs to the active clip. A multi-clip batch applies it to every source, so it is left out.
    const batchContext: V2BuildContext = sources.length > 1 ? { ...context, timeline: null } : context
    return {
      sources, recursive: false, on_error: 'continue', profile_id: null,
      ...buildSharedRequest(state(), mode, batchContext),
    }
  },

  setOvernight(update: Partial<OvernightModeConfig>): void {
    const overnight = { ...state().overnight, ...update }
    const seconds = Number.isFinite(overnight.countdownSeconds) ? overnight.countdownSeconds : 30
    overnight.countdownSeconds = Math.min(600, Math.max(5, Math.round(seconds)))
    patch({ overnight })
    if (!overnight.enabled || overnight.postQueueAction === 'none') queueActions.abortOvernightCountdown()
  },
  /**
   * Feed every queue change here. The countdown arms when pending work drains because jobs
   * finished; a user Stop or Cancel during the run never triggers the post-queue action.
   */
  observeQueueForOvernight(batches: readonly BatchSummaryView[]): void {
    const counts = countQueueWork(batches)
    if (counts.pending > 0) {
      armedBaseline ??= counts
      queueActions.abortOvernightCountdown()
      return
    }
    const baseline = armedBaseline
    armedBaseline = null
    const { overnight } = state()
    if (!baseline || !overnight.enabled || overnight.postQueueAction === 'none') return
    if (counts.finished > baseline.finished && counts.interrupted <= baseline.interrupted) {
      queueActions.startOvernightCountdown()
    }
  },
  startOvernightCountdown(): void {
    clearCountdownTimer()
    patch({ overnightRemainingSeconds: state().overnight.countdownSeconds })
    countdownTimer = setInterval(() => queueActions.tickOvernightCountdown(), 1000)
  },
  tickOvernightCountdown(): void {
    const remaining = state().overnightRemainingSeconds
    if (remaining === null) return
    if (remaining > 1) {
      patch({ overnightRemainingSeconds: remaining - 1 })
      return
    }
    clearCountdownTimer()
    patch({ overnightRemainingSeconds: null })
    const action = state().overnight.postQueueAction
    for (const handler of elapsedHandlers) handler(action)
  },
  abortOvernightCountdown(): void {
    clearCountdownTimer()
    if (state().overnightRemainingSeconds !== null) patch({ overnightRemainingSeconds: null })
  },
  onOvernightElapsed(handler: ElapsedHandler): () => void {
    elapsedHandlers.add(handler)
    return () => {
      elapsedHandlers.delete(handler)
    }
  },
  reset(): void {
    clearCountdownTimer()
    armedBaseline = null
    queueStore.setState({ ...INITIAL_QUEUE_STATE, performanceMode: readDefaultPerformanceMode() })
  },
  /**
   * The deck's Reset: every inspector setting returns to its default, but queued work, Overnight Mode,
   * any running countdown, the open drawer and the chosen output/temp folders are kept.
   */
  resetSettings(): void {
    const current = state()
    queueStore.setState({
      ...INITIAL_QUEUE_STATE,
      performanceMode: readDefaultPerformanceMode(),
      batches: current.batches,
      overnight: current.overnight,
      overnightRemainingSeconds: current.overnightRemainingSeconds,
      activeBottomDrawer: current.activeBottomDrawer,
      output: {
        ...INITIAL_QUEUE_STATE.output,
        output_root: current.output.output_root,
        temp_root: current.output.temp_root,
      },
    })
  },
}
