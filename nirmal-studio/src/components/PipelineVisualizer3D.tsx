import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent,
  type PointerEvent as ReactPointerEvent,
  type WheelEvent,
} from 'react'
import {
  AdditiveBlending,
  AmbientLight,
  BoxGeometry,
  BufferAttribute,
  BufferGeometry as ThreeBufferGeometry,
  Color,
  DirectionalLight,
  EdgesGeometry,
  GridHelper,
  Group,
  LineBasicMaterial,
  LineSegments,
  Mesh,
  MeshBasicMaterial,
  MeshStandardMaterial,
  PerspectiveCamera,
  Points,
  PointsMaterial,
  Raycaster,
  Scene,
  TorusGeometry,
  Vector2,
  WebGLRenderer,
} from 'three'
import type { BufferGeometry, Material, Object3D } from 'three'
import {
  type ProcessingStatus,
  type ProcessingTelemetry,
} from './ProcessingTelemetry'
import {
  isSubtitleMode,
  isUnsupportedRestoreUpscaleMode,
  modeNeedsRestoration,
  modeNeedsUpscale,
  type CapabilitiesProbe,
} from './upscale/subtitleWorkflow'
import {
  STAGE_ORDER,
  type BatchItemView,
  type BatchSummaryView,
  type StageKey,
  type UpscaleMode,
} from './upscale/types'
import { ACTIVE_ITEM_STATES } from './upscale/v2QueueState'

export type PipelineStageVisualStatus =
  | 'active'
  | 'paused'
  | 'completed'
  | 'failed'
  | 'cancelled'
  | 'skipped'
  | 'unavailable'
  | 'idle'

export interface PipelineStageSnapshot {
  key: StageKey
  label: string
  shortLabel: string
  description: string
  status: PipelineStageVisualStatus
  statusLabel: string
  source: 'v1-live' | 'v2-snapshot' | 'workflow-draft'
  phase: string | null
  processed: number | null
  total: number | null
  unit: string | null
  progressRatio: number | null
  throughputText: string | null
  elapsedSeconds: number | null
  etaSeconds: number | null
  cleanFrames: number | null
  positiveFrames: number | null
  replacedFrames: number | null
  lastProcessedFrame: number | null
  vramBytes: number | null
  deviceLabel: string | null
  modelId: string | null
  reason: string | null
}

export interface PipelineVisualizerCamera {
  yaw: number
  pitch: number
  zoom: number
}

export interface DerivePipelineStagesInput {
  mode: UpscaleMode
  telemetry: ProcessingTelemetry | null
  jobStatus: ProcessingStatus
  batches: BatchSummaryView[]
  coreConnected: boolean
  processingWorkersReady: boolean
  capabilities?: CapabilitiesProbe
}

export interface PipelineVisualizer3DProps extends DerivePipelineStagesInput {
  /** Optional initial selected stage for inspection. */
  initialSelectedStage?: StageKey
  /** Suspend and dispose WebGL during Lite Mode or active CUDA GPU Saver. */
  suspendWebgl?: boolean
}

export const DEFAULT_PIPELINE_CAMERA: PipelineVisualizerCamera = {
  yaw: -22,
  pitch: 18,
  zoom: 1,
}

const MIN_YAW = -68
const MAX_YAW = 68
const MIN_PITCH = -12
const MAX_PITCH = 48
const MIN_ZOOM = 0.72
const MAX_ZOOM = 1.6

const STAGE_METADATA: Record<StageKey, { label: string; shortLabel: string; description: string }> = {
  scan: {
    label: 'Scan & Detect',
    shortLabel: 'Scan',
    description: 'Coarse/fine mosaic detection and clean-frame passthrough manifest.',
  },
  restore: {
    label: 'Restore Regions',
    shortLabel: 'Restore',
    description: 'Targeted restoration for detected mosaic or blurred spans.',
  },
  verify: {
    label: 'Verify Spans',
    shortLabel: 'Verify',
    description: 'Quality and boundary checks on restored frame spans.',
  },
  upscale: {
    label: 'Upscale',
    shortLabel: 'Upscale',
    description: 'Model-aware resolution scaling using the selected verified family.',
  },
  assemble: {
    label: 'Mux & Assemble',
    shortLabel: 'Assemble',
    description: 'Lossless passthrough assembly with verified audio and timestamps.',
  },
  output_verify: {
    label: 'Verify Output',
    shortLabel: 'Out Check',
    description: 'Final frame count, duration, metadata, and playback verification.',
  },
}

const STATUS_LABELS: Record<PipelineStageVisualStatus, string> = {
  active: 'Running',
  paused: 'Paused',
  completed: 'Complete',
  failed: 'Failed',
  cancelled: 'Cancelled',
  skipped: 'Skipped',
  unavailable: 'Unavailable',
  idle: 'Idle',
}

const STATUS_COLORS: Record<PipelineStageVisualStatus, { base: number; rim: number; emissive: number }> = {
  active: { base: 0x1e5c45, rim: 0x75efbd, emissive: 0x26b981 },
  paused: { base: 0x5c4620, rim: 0xf3c275, emissive: 0x8b6220 },
  completed: { base: 0x1d4c54, rim: 0x82caff, emissive: 0x1d7589 },
  failed: { base: 0x5d242a, rim: 0xff7c87, emissive: 0x8c242e },
  cancelled: { base: 0x3f3636, rim: 0xb7a7a7, emissive: 0x2b2424 },
  skipped: { base: 0x1c2524, rim: 0x5e716a, emissive: 0x0b1211 },
  unavailable: { base: 0x1a2224, rim: 0x53666c, emissive: 0x080f11 },
  idle: { base: 0x1c3130, rim: 0x7b988c, emissive: 0x0f1f1d },
}

const ITEM_STATE_TO_STAGE: Partial<Record<BatchItemView['state'], StageKey>> = {
  scanning: 'scan',
  restoring: 'restore',
  verifying: 'verify',
  upscaling: 'upscale',
  assembling: 'assemble',
  output_verifying: 'output_verify',
}

function finiteNonNegative(value: number | null | undefined): number | null {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : null
}

function finitePositive(value: number | null | undefined): number | null {
  return typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : null
}

export function clampCameraState(camera: PipelineVisualizerCamera): PipelineVisualizerCamera {
  return {
    yaw: Math.max(MIN_YAW, Math.min(MAX_YAW, camera.yaw)),
    pitch: Math.max(MIN_PITCH, Math.min(MAX_PITCH, camera.pitch)),
    zoom: Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, Number(camera.zoom.toFixed(3)))),
  }
}

export function stepCameraState(
  camera: PipelineVisualizerCamera,
  delta: Partial<PipelineVisualizerCamera>,
): PipelineVisualizerCamera {
  return clampCameraState({
    yaw: camera.yaw + (delta.yaw ?? 0),
    pitch: camera.pitch + (delta.pitch ?? 0),
    zoom: camera.zoom + (delta.zoom ?? 0),
  })
}

export function cameraPresetForStage(stage: StageKey): PipelineVisualizerCamera {
  const index = STAGE_ORDER.indexOf(stage)
  const centered = index - (STAGE_ORDER.length - 1) / 2
  return clampCameraState({
    yaw: -centered * 11,
    pitch: 17,
    zoom: 1.08,
  })
}

function stageRequestedForMode(mode: UpscaleMode, stage: StageKey): boolean {
  if (stage === 'scan' || stage === 'restore' || stage === 'verify') return modeNeedsRestoration(mode)
  if (stage === 'upscale') return modeNeedsUpscale(mode)
  return mode !== 'subtitle_only'
}

function pickRepresentativeV2Item(batches: BatchSummaryView[]): BatchItemView | null {
  let fallback: BatchItemView | null = null
  for (const batch of batches) {
    for (const item of batch.items) {
      if (ACTIVE_ITEM_STATES.has(item.state) || item.state === 'stopping' || item.state === 'cancelling') {
        return item
      }
      if (!fallback && (item.stages?.length || item.progress || item.profile)) {
        fallback = item
      }
    }
  }
  return fallback
}

function formatCount(value: number | null): string {
  return value === null ? '—' : new Intl.NumberFormat(undefined, { maximumFractionDigits: 0 }).format(value)
}

function formatDuration(value: number | null): string {
  if (value === null) return '—'
  if (value > 0 && value < 1) return '<1s'
  const seconds = Math.floor(value)
  const hours = Math.floor(seconds / 3600)
  const minutes = Math.floor((seconds % 3600) / 60)
  const remainder = seconds % 60
  if (hours > 0) return `${hours}h ${minutes}m`
  if (minutes > 0) return `${minutes}m ${remainder}s`
  return `${remainder}s`
}

function formatVram(bytes: number | null): string {
  if (bytes === null) return '—'
  if (bytes >= 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GiB`
  return `${(bytes / (1024 * 1024)).toFixed(0)} MiB`
}

function formatThroughputText(value: number | null | undefined, unit: string | null | undefined): string | null {
  const numeric = finiteNonNegative(value)
  if (numeric === null || !unit) return null
  const formatted = new Intl.NumberFormat(undefined, { maximumFractionDigits: 1 }).format(numeric)
  return `${formatted} ${unit}`
}

function mapV2StageRunState(state: string): PipelineStageVisualStatus {
  switch (state) {
    case 'running':
      return 'active'
    case 'paused':
      return 'paused'
    case 'completed':
      return 'completed'
    case 'failed':
      return 'failed'
    case 'skipped':
      return 'skipped'
    default:
      return 'idle'
  }
}

export function derivePipelineStages(input: DerivePipelineStagesInput): PipelineStageSnapshot[] {
  const {
    mode,
    telemetry,
    jobStatus,
    batches,
    coreConnected,
    processingWorkersReady,
    capabilities,
  } = input

  const unsupportedCombined = isUnsupportedRestoreUpscaleMode(mode)
  const isStage1Complete = telemetry?.status === 'stage-complete' || jobStatus === 'stage-complete'
  const v2Item = pickRepresentativeV2Item(batches)
  const v2ActiveStage = v2Item ? (v2Item.stage ?? ITEM_STATE_TO_STAGE[v2Item.state] ?? null) : null
  const pipelineBlockedReason = capabilities?.state === 'loaded' && capabilities.value.pipeline && !capabilities.value.pipeline.available
    ? capabilities.value.pipeline.reason ?? capabilities.value.pipeline.reason_code ?? 'Pipeline unavailable'
    : null

  return STAGE_ORDER.map((key) => {
    const meta = STAGE_METADATA[key]
    const requested = stageRequestedForMode(mode, key)
    const base: PipelineStageSnapshot = {
      key,
      label: meta.label,
      shortLabel: meta.shortLabel,
      description: meta.description,
      status: 'idle',
      statusLabel: STATUS_LABELS.idle,
      source: 'workflow-draft',
      phase: null,
      processed: null,
      total: null,
      unit: null,
      progressRatio: null,
      throughputText: null,
      elapsedSeconds: null,
      etaSeconds: null,
      cleanFrames: null,
      positiveFrames: null,
      replacedFrames: null,
      lastProcessedFrame: null,
      vramBytes: null,
      deviceLabel: null,
      modelId: null,
      reason: null,
    }

    // 1. Live Stage 1 / v1 event telemetry takes precedence when matching this stage.
    if (telemetry && telemetry.stage === key) {
      const processed = finiteNonNegative(telemetry.processed)
      const total = finitePositive(telemetry.total)
      const progressPercent = finiteNonNegative(telemetry.progressPercent)
      const isComplete = telemetry.status === 'stage-complete' || telemetry.status === 'completed'
      const ratio = isComplete
        ? null
        : processed !== null && total !== null
          ? Math.max(0, Math.min(1, processed / total))
          : progressPercent !== null
            ? Math.max(0, Math.min(1, progressPercent / 100))
            : null
      const status: PipelineStageVisualStatus = telemetry.status === 'running'
        ? 'active'
        : telemetry.status === 'stage-complete' || telemetry.status === 'completed'
          ? 'completed'
          : telemetry.status === 'paused'
            ? 'paused'
            : telemetry.status === 'failed'
              ? 'failed'
              : telemetry.status === 'cancelled'
                ? 'cancelled'
                : 'idle'
      const etaRaw = isComplete ? null : finiteNonNegative(telemetry.etaSeconds)
      const displayEta = key === 'scan' && etaRaw === 0 ? null : etaRaw
      const throughputText = isComplete || !telemetry.throughput
        ? null
        : formatThroughputText(telemetry.throughput.value, telemetry.throughput.unit)
      return {
        ...base,
        status,
        statusLabel: telemetry.status === 'stage-complete' ? 'Stage 1 complete' : STATUS_LABELS[status],
        source: 'v1-live',
        phase: telemetry.phase,
        processed: isComplete ? null : processed,
        total: isComplete ? null : total,
        unit: telemetry.unit,
        progressRatio: ratio,
        throughputText,
        elapsedSeconds: finiteNonNegative(telemetry.elapsedSeconds),
        etaSeconds: displayEta,
        cleanFrames: finiteNonNegative(telemetry.cleanFrames),
        positiveFrames: finiteNonNegative(telemetry.positiveFrames),
        replacedFrames: finiteNonNegative(telemetry.replacedFrames),
        lastProcessedFrame: finiteNonNegative(telemetry.lastProcessedFrame),
        reason: telemetry.status === 'stage-complete' ? 'Overall restoration pipeline has not completed.' : null,
      }
    }

    // 2. If Stage 1 completed without active v2 batch telemetry, mark downstream stages unavailable.
    if (isStage1Complete && key !== 'scan' && !v2Item) {
      return {
        ...base,
        status: 'unavailable',
        statusLabel: STATUS_LABELS.unavailable,
        source: 'v1-live',
        reason: 'Later pipeline stages are gated while only Stage 1 scan is active.',
      }
    }

    // 3. Real API v2 job snapshot stage runs and telemetry (never fabricated).
    if (v2Item) {
      const stageRun = v2Item.stages?.find((entry) => entry.stage === key)
      if (stageRun) {
        const status = mapV2StageRunState(stageRun.state)
        const isTargetStage = v2ActiveStage === key
        const completedWindows = isTargetStage ? finiteNonNegative(v2Item.progress?.completed_windows) : null
        const totalWindows = isTargetStage ? finitePositive(v2Item.progress?.total_windows) : null
        const currentFrame = isTargetStage ? finiteNonNegative(v2Item.progress?.current_frame) : null
        const totalFrames = isTargetStage ? finitePositive(v2Item.total_frames_planned) : null
        const useWindows = completedWindows !== null && totalWindows !== null
        const useFrames = !useWindows && currentFrame !== null && totalFrames !== null
        const ratio = useWindows
          ? Math.max(0, Math.min(1, completedWindows / totalWindows))
          : useFrames
            ? Math.max(0, Math.min(1, currentFrame / totalFrames))
            : null
        const isUpscale = key === 'upscale'
        const vramBytes = isUpscale ? finitePositive(v2Item.profile?.vram_bytes) : null
        return {
          ...base,
          status,
          statusLabel: STATUS_LABELS[status],
          source: 'v2-snapshot',
          phase: isTargetStage ? v2Item.state.replaceAll('_', ' ') : null,
          processed: useWindows ? completedWindows : useFrames ? currentFrame : isTargetStage ? currentFrame : null,
          total: useWindows ? totalWindows : useFrames ? totalFrames : null,
          unit: useWindows ? 'windows' : currentFrame !== null || totalFrames !== null ? 'frames' : null,
          progressRatio: ratio,
          throughputText: isTargetStage && !v2Item.telemetry_stalled && v2Item.observed_throughput
            ? formatThroughputText(v2Item.observed_throughput.value, v2Item.observed_throughput.unit)
            : null,
          elapsedSeconds: isUpscale ? finiteNonNegative(v2Item.profile?.elapsed_seconds) : null,
          etaSeconds: isTargetStage && !v2Item.telemetry_stalled
            ? finiteNonNegative(v2Item.observed_eta?.seconds)
            : null,
          vramBytes,
          deviceLabel: isUpscale
            ? (v2Item.profile?.selected_device ?? v2Item.progress?.effective_device ?? null)
            : null,
          modelId: isUpscale
            ? (v2Item.profile?.model_id ?? v2Item.progress?.model_id ?? null)
            : null,
          reason: stageRun.error?.message ?? stageRun.reason ?? null,
        }
      }

      if (v2ActiveStage === key) {
        const status: PipelineStageVisualStatus = v2Item.state === 'paused' || v2Item.state === 'stopping' || v2Item.state === 'stopped'
          ? 'paused'
          : v2Item.state === 'failed'
            ? 'failed'
            : v2Item.state === 'cancelled'
              ? 'cancelled'
              : 'active'
        const completedWindows = finiteNonNegative(v2Item.progress?.completed_windows)
        const totalWindows = finitePositive(v2Item.progress?.total_windows)
        const currentFrame = finiteNonNegative(v2Item.progress?.current_frame)
        const totalFrames = finitePositive(v2Item.total_frames_planned)
        const useWindows = completedWindows !== null && totalWindows !== null
        const useFrames = !useWindows && currentFrame !== null && totalFrames !== null
        const ratio = useWindows
          ? Math.max(0, Math.min(1, completedWindows / totalWindows))
          : useFrames
            ? Math.max(0, Math.min(1, currentFrame / totalFrames))
            : null
        return {
          ...base,
          status,
          statusLabel: STATUS_LABELS[status],
          source: 'v2-snapshot',
          phase: v2Item.state.replaceAll('_', ' '),
          processed: useWindows ? completedWindows : useFrames ? currentFrame : currentFrame,
          total: useWindows ? totalWindows : useFrames ? totalFrames : null,
          unit: useWindows ? 'windows' : currentFrame !== null || totalFrames !== null ? 'frames' : null,
          progressRatio: ratio,
          throughputText: !v2Item.telemetry_stalled && v2Item.observed_throughput
            ? formatThroughputText(v2Item.observed_throughput.value, v2Item.observed_throughput.unit)
            : null,
          elapsedSeconds: key === 'upscale' ? finiteNonNegative(v2Item.profile?.elapsed_seconds) : null,
          etaSeconds: !v2Item.telemetry_stalled ? finiteNonNegative(v2Item.observed_eta?.seconds) : null,
          vramBytes: key === 'upscale' ? finitePositive(v2Item.profile?.vram_bytes) : null,
          deviceLabel: key === 'upscale'
            ? (v2Item.profile?.selected_device ?? v2Item.progress?.effective_device ?? null)
            : null,
          modelId: key === 'upscale'
            ? (v2Item.profile?.model_id ?? v2Item.progress?.model_id ?? null)
            : null,
          reason: v2Item.error?.message ?? v2Item.reason ?? null,
        }
      }
    }

    // 4. Draft workflow & honest readiness gating.
    if (!requested) {
      return {
        ...base,
        status: 'skipped',
        statusLabel: STATUS_LABELS.skipped,
        reason: mode === 'subtitle_only'
          ? 'Skipped in subtitle-only workflow.'
          : `Skipped in ${mode.replaceAll('_', ' ')} mode.`,
      }
    }

    if (unsupportedCombined) {
      return {
        ...base,
        status: 'unavailable',
        statusLabel: STATUS_LABELS.unavailable,
        reason: `${mode} is unavailable until a v2 executor implements combined restoration and upscaling.`,
      }
    }

    if (key !== 'scan' && (!coreConnected || !processingWorkersReady)) {
      return {
        ...base,
        status: 'unavailable',
        statusLabel: STATUS_LABELS.unavailable,
        reason: pipelineBlockedReason
          ?? (!coreConnected
            ? 'Core runtime is not connected.'
            : 'Processing workers are not ready for later pipeline stages.'),
      }
    }

    return {
      ...base,
      status: 'idle',
      statusLabel: STATUS_LABELS.idle,
      reason: coreConnected ? 'Waiting for job events.' : 'Waiting for local core connection.',
    }
  })
}

interface StageMeshNode {
  key: StageKey
  group: Group
  baseMaterial: MeshStandardMaterial
  coreMesh: Mesh
  coreMaterial: MeshStandardMaterial
  rimMaterial: LineBasicMaterial
  haloMesh: Mesh
  haloMaterial: MeshBasicMaterial
  pulseRingMesh: Mesh
  pulseRingMaterial: MeshBasicMaterial
  hitMesh: Mesh
  status: PipelineStageVisualStatus
  selected: boolean
}

interface SceneController {
  renderNow: () => void
  syncStages: (stages: PipelineStageSnapshot[], selected: StageKey) => void
  syncCamera: (target: PipelineVisualizerCamera, immediate: boolean) => void
  dispose: () => void
}

// Chromium/WebView2 cap live WebGL contexts (about 16 per page). dispose() frees GPU
// resources but does not always release the context itself, so repeated tab mounts
// could exhaust the cap. forceContextLoss() releases it explicitly.
function releaseRendererContext(renderer: WebGLRenderer | null): void {
  if (!renderer) return
  renderer.dispose()
  if (typeof renderer.forceContextLoss === 'function') {
    renderer.forceContextLoss()
  }
}

function getStageWorldX(index: number): number {
  return (index - (STAGE_ORDER.length - 1) / 2) * 1.95
}

function getStageWorldZ(index: number): number {
  const centered = Math.abs(index - (STAGE_ORDER.length - 1) / 2)
  return -centered * 0.22
}

export function PipelineVisualizer3D({
  mode,
  telemetry,
  jobStatus,
  batches,
  coreConnected,
  processingWorkersReady,
  capabilities,
  initialSelectedStage = 'scan',
  suspendWebgl = false,
}: PipelineVisualizer3DProps) {
  const stages = useMemo(
    () => derivePipelineStages({
      mode,
      telemetry,
      jobStatus,
      batches,
      coreConnected,
      processingWorkersReady,
      capabilities,
    }),
    [batches, capabilities, coreConnected, jobStatus, mode, processingWorkersReady, telemetry],
  )
  const [selectedStage, setSelectedStage] = useState<StageKey>(initialSelectedStage)
  const [camera, setCamera] = useState<PipelineVisualizerCamera>(DEFAULT_PIPELINE_CAMERA)
  const [renderMode, setRenderMode] = useState<'css3d' | 'webgl'>('css3d')
  const [isDragging, setIsDragging] = useState(false)

  const viewportRef = useRef<HTMLDivElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const controllerRef = useRef<SceneController | null>(null)
  const dragRef = useRef<{
    pointerId: number
    startX: number
    startY: number
    lastX: number
    lastY: number
    moved: boolean
  } | null>(null)

  const selectedSnapshot = stages.find((entry) => entry.key === selectedStage) ?? stages[0]!
  const hasLiveTelemetry = stages.some((entry) => entry.source !== 'workflow-draft')
  const includesSubtitles = isSubtitleMode(mode)

  const focusStage = useCallback((stage: StageKey) => {
    setSelectedStage(stage)
    setCamera(cameraPresetForStage(stage))
  }, [])

  const adjustCamera = useCallback((delta: Partial<PipelineVisualizerCamera>) => {
    setCamera((current) => stepCameraState(current, delta))
  }, [])

  const resetCamera = useCallback(() => {
    setCamera(DEFAULT_PIPELINE_CAMERA)
  }, [])

  // Mount WebGL scene once on client; dispose immediately when suspendWebgl is true (Lite Mode / GPU Saver).
  useEffect(() => {
    if (suspendWebgl) {
      setRenderMode('css3d')
      controllerRef.current = null
      return
    }
    const canvas = canvasRef.current
    const viewport = viewportRef.current
    if (!canvas || !viewport || typeof window === 'undefined') return

    let renderer: WebGLRenderer | null = null
    let resizeObserver: ResizeObserver | null = null
    let rafId = 0
    let disposed = false
    const geometries: BufferGeometry[] = []
    const materials: Material[] = []
    const stageNodes = new Map<StageKey, StageMeshNode>()
    const connectorMaterials: LineBasicMaterial[] = []
    const hitTargets: Object3D[] = []

    const reducedMotionQuery = typeof window.matchMedia === 'function'
      ? window.matchMedia('(prefers-reduced-motion: reduce)')
      : null

    let currentCam = { ...DEFAULT_PIPELINE_CAMERA }
    let targetCam = { ...DEFAULT_PIPELINE_CAMERA }

    try {
      renderer = new WebGLRenderer({ canvas, alpha: true, antialias: true, powerPreference: 'low-power' })
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
      renderer.setClearColor(0x000000, 0)

      const scene = new Scene()
      const threeCamera = new PerspectiveCamera(36, 16 / 9, 0.1, 60)

      const ambient = new AmbientLight(0x6ee7f9, 1.05)
      const keyLight = new DirectionalLight(0xe0f7ff, 1.55)
      keyLight.position.set(4, 9, 7)
      const rimLight = new DirectionalLight(0xa78bfa, 0.95)
      rimLight.position.set(-7, 4, -5)
      scene.add(ambient, keyLight, rimLight)

      const grid = new GridHelper(16, 18, 0x22d3ee, 0x1e293b)
      grid.position.y = -0.62
      if (Array.isArray(grid.material)) {
        for (const mat of grid.material) {
          mat.transparent = true
          mat.opacity = 0.35
          materials.push(mat)
        }
      } else {
        grid.material.transparent = true
        grid.material.opacity = 0.35
        materials.push(grid.material)
      }
      geometries.push(grid.geometry)
      scene.add(grid)

      const baseGeo = new BoxGeometry(1.38, 0.14, 1.38)
      const baseEdgesGeo = new EdgesGeometry(baseGeo)
      const coreGeo = new BoxGeometry(0.92, 1, 0.92)
      const coreEdgesGeo = new EdgesGeometry(coreGeo)
      const haloGeo = new TorusGeometry(0.86, 0.028, 12, 56)
      const pulseRingGeo = new TorusGeometry(1.06, 0.018, 10, 56)
      const hitGeo = new BoxGeometry(1.5, 1.7, 1.5)
      geometries.push(baseGeo, baseEdgesGeo, coreGeo, coreEdgesGeo, haloGeo, pulseRingGeo, hitGeo)

      const hitMaterial = new MeshBasicMaterial({ transparent: true, opacity: 0, depthWrite: false })
      materials.push(hitMaterial)

      STAGE_ORDER.forEach((key, index) => {
        const group = new Group()
        group.position.set(getStageWorldX(index), 0, getStageWorldZ(index))

        const baseMaterial = new MeshStandardMaterial({
          color: 0x162624,
          roughness: 0.45,
          metalness: 0.25,
          transparent: true,
          opacity: 0.92,
        })
        const rimMaterial = new LineBasicMaterial({ color: 0x7b988c, transparent: true, opacity: 0.8 })
        const coreMaterial = new MeshStandardMaterial({
          color: 0x1c3130,
          emissive: 0x0f1f1d,
          emissiveIntensity: 0.55,
          roughness: 0.32,
          metalness: 0.35,
          transparent: true,
          opacity: 0.88,
        })
        const haloMaterial = new MeshBasicMaterial({
          color: 0x22d3ee,
          transparent: true,
          opacity: 0.82,
        })
        const pulseRingMaterial = new MeshBasicMaterial({
          color: 0x8b5cf6,
          transparent: true,
          opacity: 0.42,
        })
        materials.push(baseMaterial, rimMaterial, coreMaterial, haloMaterial, pulseRingMaterial)

        const baseMesh = new Mesh(baseGeo, baseMaterial)
        baseMesh.position.y = -0.34
        const baseEdges = new LineSegments(baseEdgesGeo, rimMaterial)
        baseEdges.position.y = -0.34

        const coreMesh = new Mesh(coreGeo, coreMaterial)
        const coreEdges = new LineSegments(coreEdgesGeo, rimMaterial)
        coreMesh.add(coreEdges)
        coreMesh.scale.y = 0.28
        coreMesh.position.y = -0.27 + 0.14

        const haloMesh = new Mesh(haloGeo, haloMaterial)
        haloMesh.rotation.x = Math.PI / 2
        haloMesh.position.y = -0.26
        haloMesh.visible = false

        const pulseRingMesh = new Mesh(pulseRingGeo, pulseRingMaterial)
        pulseRingMesh.rotation.x = Math.PI / 2
        pulseRingMesh.position.y = -0.24
        pulseRingMesh.visible = false

        const hitMesh = new Mesh(hitGeo, hitMaterial)
        hitMesh.position.y = 0.2
        hitMesh.userData.stageKey = key
        hitTargets.push(hitMesh)

        group.add(baseMesh, baseEdges, coreMesh, haloMesh, pulseRingMesh, hitMesh)
        scene.add(group)
        stageNodes.set(key, {
          key,
          group,
          baseMaterial,
          coreMesh,
          coreMaterial,
          rimMaterial,
          haloMesh,
          haloMaterial,
          pulseRingMesh,
          pulseRingMaterial,
          hitMesh,
          status: 'idle',
          selected: false,
        })

        if (index < STAGE_ORDER.length - 1) {
          const lineGeo = new BoxGeometry(0.58, 0.03, 0.05)
          const lineEdgesGeo = new EdgesGeometry(lineGeo)
          const lineMat = new LineBasicMaterial({ color: 0x45635a, transparent: true, opacity: 0.65 })
          geometries.push(lineGeo, lineEdgesGeo)
          materials.push(lineMat)
          connectorMaterials.push(lineMat)
          const nextX = getStageWorldX(index + 1)
          const nextZ = getStageWorldZ(index + 1)
          const midX = (getStageWorldX(index) + nextX) / 2
          const midZ = (getStageWorldZ(index) + nextZ) / 2
          const angle = Math.atan2(nextZ - getStageWorldZ(index), nextX - getStageWorldX(index))
          const connector = new LineSegments(lineEdgesGeo, lineMat)
          connector.position.set(midX, -0.34, midZ)
          connector.rotation.y = -angle
          scene.add(connector)
        }
      })

      // Animated floating neon energy particles traveling along the 6-stage pipeline path
      const PARTICLE_COUNT = 54
      const particlePositions = new Float32Array(PARTICLE_COUNT * 3)
      const particleColors = new Float32Array(PARTICLE_COUNT * 3)
      const particleProgress = new Float32Array(PARTICLE_COUNT)
      const particleSpeeds = new Float32Array(PARTICLE_COUNT)
      const particleOrbits = new Float32Array(PARTICLE_COUNT)
      const particlePhases = new Float32Array(PARTICLE_COUNT)
      const paletteColors = [new Color(0x22d3ee), new Color(0x8b5cf6), new Color(0x10b981)]
      const minX = getStageWorldX(0) - 0.6
      const maxX = getStageWorldX(STAGE_ORDER.length - 1) + 0.6
      const spanX = maxX - minX

      for (let i = 0; i < PARTICLE_COUNT; i += 1) {
        const frac = i / PARTICLE_COUNT
        particleProgress[i] = frac
        particleSpeeds[i] = 0.055 + (i % 5) * 0.012
        particleOrbits[i] = 0.14 + (i % 4) * 0.065
        particlePhases[i] = (i * 1.73) % (Math.PI * 2)
        const c = paletteColors[i % paletteColors.length]!
        particleColors[i * 3] = c.r
        particleColors[i * 3 + 1] = c.g
        particleColors[i * 3 + 2] = c.b
      }

      const particleGeo = new ThreeBufferGeometry()
      const positionAttr = new BufferAttribute(particlePositions, 3)
      particleGeo.setAttribute('position', positionAttr)
      particleGeo.setAttribute('color', new BufferAttribute(particleColors, 3))
      const particleMat = new PointsMaterial({
        size: 0.13,
        vertexColors: true,
        transparent: true,
        opacity: 0.85,
        depthWrite: false,
        blending: AdditiveBlending,
      })
      geometries.push(particleGeo)
      materials.push(particleMat)
      const energyParticles = new Points(particleGeo, particleMat)
      scene.add(energyParticles)

      let hasActiveStage = false
      let lastFrameTs = performance.now()
      let ambientClock = 0

      const updateParticlesAndRings = (elapsedSec: number, dtSec: number) => {
        const speedBoost = hasActiveStage ? 1.85 : 1.0
        for (let i = 0; i < PARTICLE_COUNT; i += 1) {
          let t = particleProgress[i]! + particleSpeeds[i]! * speedBoost * dtSec
          if (t > 1) t -= 1
          particleProgress[i] = t
          const wx = minX + t * spanX
          const stageFloat = t * (STAGE_ORDER.length - 1)
          const centered = Math.abs(stageFloat - (STAGE_ORDER.length - 1) / 2)
          const baseZ = -centered * 0.22
          const orbit = particleOrbits[i]!
          const phase = particlePhases[i]! + elapsedSec * (1.8 + (i % 3) * 0.4)
          particlePositions[i * 3] = wx
          particlePositions[i * 3 + 1] = -0.05 + Math.sin(phase) * orbit + Math.sin(t * Math.PI) * 0.22
          particlePositions[i * 3 + 2] = baseZ + Math.cos(phase) * orbit * 1.15
        }
        positionAttr.needsUpdate = true

        let idx = 0
        for (const node of stageNodes.values()) {
          const phase = elapsedSec * 2.4 + idx * 0.7
          if (node.haloMesh.visible) {
            const innerPulse = 1 + Math.sin(phase) * 0.045
            node.haloMesh.scale.set(innerPulse, innerPulse, 1)
            node.haloMaterial.opacity = 0.68 + Math.sin(phase) * 0.22
          }
          if (node.pulseRingMesh.visible) {
            const wave = (elapsedSec * (node.status === 'active' ? 0.95 : 0.6) + idx * 0.25) % 1
            const outerScale = 0.96 + wave * 0.32
            node.pulseRingMesh.scale.set(outerScale, outerScale, 1)
            node.pulseRingMaterial.opacity = (1 - wave) * (node.status === 'active' ? 0.72 : 0.48)
          }
          idx += 1
        }
      }

      updateParticlesAndRings(0, 0)

      const applyCameraTransform = (cam: PipelineVisualizerCamera) => {
        const yawRad = (cam.yaw * Math.PI) / 180
        const pitchRad = (cam.pitch * Math.PI) / 180
        const radius = 11.4 / cam.zoom
        threeCamera.position.set(
          Math.sin(yawRad) * Math.cos(pitchRad) * radius,
          Math.sin(pitchRad) * radius + 0.6,
          Math.cos(yawRad) * Math.cos(pitchRad) * radius,
        )
        threeCamera.lookAt(0, 0.05, -0.15)
      }

      const renderNow = () => {
        if (disposed || !renderer) return
        applyCameraTransform(currentCam)
        renderer.render(scene, threeCamera)
      }

      const stepAnimation = (now: number) => {
        rafId = 0
        if (disposed) return
        if (typeof document !== 'undefined' && document.hidden) {
          lastFrameTs = now
          return
        }
        const dtSec = Math.min(0.05, Math.max(0, (now - lastFrameTs) / 1000))
        lastFrameTs = now
        ambientClock += dtSec

        const ease = 0.22
        const dyaw = targetCam.yaw - currentCam.yaw
        const dpitch = targetCam.pitch - currentCam.pitch
        const dzoom = targetCam.zoom - currentCam.zoom
        if (Math.abs(dyaw) < 0.05 && Math.abs(dpitch) < 0.05 && Math.abs(dzoom) < 0.002) {
          currentCam = { ...targetCam }
        } else {
          currentCam = {
            yaw: currentCam.yaw + dyaw * ease,
            pitch: currentCam.pitch + dpitch * ease,
            zoom: currentCam.zoom + dzoom * ease,
          }
        }

        if (!reducedMotionQuery?.matches) {
          updateParticlesAndRings(ambientClock, dtSec)
        }
        renderNow()

        const cameraStillMoving =
          Math.abs(targetCam.yaw - currentCam.yaw) >= 0.05 ||
          Math.abs(targetCam.pitch - currentCam.pitch) >= 0.05 ||
          Math.abs(targetCam.zoom - currentCam.zoom) >= 0.002

        if (!reducedMotionQuery?.matches || cameraStillMoving) {
          rafId = window.requestAnimationFrame(stepAnimation)
        }
      }

      const ensureLoopRunning = () => {
        if (disposed || rafId !== 0) return
        if (typeof document !== 'undefined' && document.hidden) return
        lastFrameTs = performance.now()
        rafId = window.requestAnimationFrame(stepAnimation)
      }

      const onVisibilityChange = () => {
        if (typeof document === 'undefined' || disposed) return
        if (document.hidden) {
          if (rafId !== 0) {
            window.cancelAnimationFrame(rafId)
            rafId = 0
          }
        } else if (!reducedMotionQuery?.matches) {
          ensureLoopRunning()
        }
      }
      if (typeof document !== 'undefined') {
        document.addEventListener('visibilitychange', onVisibilityChange)
      }

      const syncCamera = (next: PipelineVisualizerCamera, immediate: boolean) => {
        targetCam = { ...next }
        if (immediate || reducedMotionQuery?.matches) {
          currentCam = { ...targetCam }
          renderNow()
          return
        }
        ensureLoopRunning()
      }

      const syncStages = (nextStages: PipelineStageSnapshot[], selected: StageKey) => {
        hasActiveStage = nextStages.some((entry) => entry.status === 'active')
        nextStages.forEach((stage, index) => {
          const node = stageNodes.get(stage.key)
          if (!node) return
          const palette = STATUS_COLORS[stage.status]
          node.status = stage.status
          node.selected = stage.key === selected
          node.baseMaterial.color = new Color(stage.status === 'skipped' || stage.status === 'unavailable' ? 0x101818 : 0x172b28)
          node.baseMaterial.opacity = stage.status === 'skipped' ? 0.45 : stage.status === 'unavailable' ? 0.56 : 0.92
          node.coreMaterial.color = new Color(palette.base)
          node.coreMaterial.emissive = new Color(palette.emissive)
          node.coreMaterial.emissiveIntensity = stage.status === 'active'
            ? 1.05
            : stage.status === 'completed'
              ? 0.72
              : stage.status === 'failed'
                ? 0.85
                : stage.status === 'paused'
                  ? 0.62
                  : 0.28
          node.coreMaterial.opacity = stage.status === 'skipped' ? 0.28 : stage.status === 'unavailable' ? 0.36 : 0.92
          node.rimMaterial.color = new Color(palette.rim)
          node.rimMaterial.opacity = stage.key === selected ? 1 : stage.status === 'skipped' || stage.status === 'unavailable' ? 0.36 : 0.8
          // Only reflect measured progress height; unknown/idle/active-without-total stays a flat honest slab.
          const coreHeight = stage.status === 'completed'
            ? 1.15
            : stage.progressRatio !== null
              ? 0.28 + stage.progressRatio * 0.87
              : stage.status === 'active'
                ? 0.48
                : stage.status === 'skipped' || stage.status === 'unavailable'
                  ? 0.16
                  : 0.3
          node.coreMesh.scale.y = coreHeight
          node.coreMesh.position.y = -0.27 + coreHeight / 2
          const showHalo = stage.key === selected || stage.status === 'active'
          node.haloMesh.visible = showHalo
          node.haloMaterial.color = new Color(stage.status === 'active' ? 0x10b981 : palette.rim)
          node.pulseRingMesh.visible = showHalo
          node.pulseRingMaterial.color = new Color(stage.status === 'active' ? 0x22d3ee : 0x8b5cf6)

          if (index < nextStages.length - 1) {
            const connector = connectorMaterials[index]
            const nextStage = nextStages[index + 1]!
            if (connector) {
              const lit = (stage.status === 'completed' || stage.status === 'active')
                && nextStage.status !== 'skipped'
                && nextStage.status !== 'unavailable'
              connector.color = new Color(lit ? 0x22d3ee : 0x3b514a)
              connector.opacity = stage.status === 'skipped' || nextStage.status === 'skipped' ? 0.25 : lit ? 0.92 : 0.48
            }
          }
        })
        renderNow()
        if (!reducedMotionQuery?.matches) {
          ensureLoopRunning()
        }
      }

      const resize = () => {
        if (!renderer) return
        const bounds = viewport.getBoundingClientRect()
        const width = Math.max(1, Math.round(bounds.width))
        const height = Math.max(1, Math.round(bounds.height))
        renderer.setSize(width, height, false)
        threeCamera.aspect = width / height
        threeCamera.updateProjectionMatrix()
        renderNow()
      }

      const raycaster = new Raycaster()
      const pointerNdc = new Vector2()
      const pickStageAt = (clientX: number, clientY: number): StageKey | null => {
        const bounds = canvas.getBoundingClientRect()
        if (bounds.width <= 0 || bounds.height <= 0) return null
        pointerNdc.set(
          ((clientX - bounds.left) / bounds.width) * 2 - 1,
          -((clientY - bounds.top) / bounds.height) * 2 + 1,
        )
        raycaster.setFromCamera(pointerNdc, threeCamera)
        const hits = raycaster.intersectObjects(hitTargets, false)
        const stageKey = hits[0]?.object.userData?.stageKey
        return typeof stageKey === 'string' && STAGE_ORDER.includes(stageKey as StageKey)
          ? (stageKey as StageKey)
          : null
      }

      canvas.dataset.stagePicker = 'ready'
      const onCanvasClick = (event: MouseEvent) => {
        if (dragRef.current?.moved) return
        const hit = pickStageAt(event.clientX, event.clientY)
        if (hit) setSelectedStage(hit)
      }
      canvas.addEventListener('click', onCanvasClick)

      if (typeof ResizeObserver !== 'undefined') {
        resizeObserver = new ResizeObserver(resize)
        resizeObserver.observe(viewport)
      }
      resize()
      if (!reducedMotionQuery?.matches) {
        ensureLoopRunning()
      }

      const controller: SceneController = {
        renderNow,
        syncStages,
        syncCamera,
        dispose: () => {
          disposed = true
          if (rafId !== 0) window.cancelAnimationFrame(rafId)
          if (typeof document !== 'undefined') {
            document.removeEventListener('visibilitychange', onVisibilityChange)
          }
          canvas.removeEventListener('click', onCanvasClick)
          resizeObserver?.disconnect()
          for (const geo of geometries) geo.dispose()
          for (const mat of materials) mat.dispose()
          releaseRendererContext(renderer)
        },
      }
      controllerRef.current = controller
      setRenderMode('webgl')

      return () => {
        controller.dispose()
        controllerRef.current = null
      }
    } catch {
      for (const geo of geometries) geo.dispose()
      for (const mat of materials) mat.dispose()
      releaseRendererContext(renderer)
      controllerRef.current = null
      setRenderMode('css3d')
    }
  }, [suspendWebgl])

  // Push stage telemetry updates into the active WebGL scene without recreating renderer resources.
  useEffect(() => {
    controllerRef.current?.syncStages(stages, selectedStage)
  }, [selectedStage, stages])

  // Push interactive camera target changes into the WebGL scene.
  useEffect(() => {
    controllerRef.current?.syncCamera(camera, isDragging)
  }, [camera, isDragging])

  const handlePointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.button !== 0) return
    dragRef.current = {
      pointerId: event.pointerId,
      startX: event.clientX,
      startY: event.clientY,
      lastX: event.clientX,
      lastY: event.clientY,
      moved: false,
    }
    setIsDragging(true)
    event.currentTarget.setPointerCapture?.(event.pointerId)
  }

  const handlePointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current
    if (!drag || drag.pointerId !== event.pointerId) return
    const dx = event.clientX - drag.lastX
    const dy = event.clientY - drag.lastY
    drag.lastX = event.clientX
    drag.lastY = event.clientY
    const totalMove = Math.hypot(event.clientX - drag.startX, event.clientY - drag.startY)
    if (totalMove >= 6) drag.moved = true
    if (dx !== 0 || dy !== 0) {
      adjustCamera({ yaw: dx * 0.35, pitch: -dy * 0.25 })
    }
  }

  const handlePointerUp = (event: ReactPointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current
    if (!drag || drag.pointerId !== event.pointerId) return
    event.currentTarget.releasePointerCapture?.(event.pointerId)
    // Clear dragging state after click event can inspect `moved`.
    const moved = drag.moved
    setIsDragging(false)
    if (moved) {
      window.setTimeout(() => {
        if (dragRef.current?.pointerId === event.pointerId) dragRef.current = null
      }, 0)
    } else {
      dragRef.current = null
    }
  }

  const handleWheel = (event: WheelEvent<HTMLDivElement>) => {
    event.preventDefault()
    adjustCamera({ zoom: event.deltaY < 0 ? 0.08 : -0.08 })
  }

  const handleViewportKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key === 'ArrowLeft') {
      event.preventDefault()
      adjustCamera({ yaw: -8 })
    } else if (event.key === 'ArrowRight') {
      event.preventDefault()
      adjustCamera({ yaw: 8 })
    } else if (event.key === 'ArrowUp') {
      event.preventDefault()
      adjustCamera({ pitch: 5 })
    } else if (event.key === 'ArrowDown') {
      event.preventDefault()
      adjustCamera({ pitch: -5 })
    } else if (event.key === '+' || event.key === '=') {
      event.preventDefault()
      adjustCamera({ zoom: 0.1 })
    } else if (event.key === '-' || event.key === '_') {
      event.preventDefault()
      adjustCamera({ zoom: -0.1 })
    } else if (event.key === '0' || event.key.toLowerCase() === 'r') {
      event.preventDefault()
      resetCamera()
    }
  }

  const cssDeckTransform = `perspective(1050px) rotateX(${camera.pitch}deg) rotateY(${camera.yaw}deg) scale(${camera.zoom})`

  return (
    <section
      className="pipeline-viz-panel"
      aria-labelledby="pipeline-viz-title"
      data-render-mode={renderMode}
      data-has-live-telemetry={hasLiveTelemetry ? 'true' : 'false'}
    >
      <header className="pipeline-viz-head">
        <div>
          <p className="eyebrow">Spatial pipeline view · real telemetry only</p>
          <h2 id="pipeline-viz-title">3D pipeline visualizer</h2>
        </div>
        <div className="pipeline-viz-head-meta">
          <span className={`pipeline-viz-badge${hasLiveTelemetry ? ' pipeline-viz-badge-live' : ''}`}>
            {hasLiveTelemetry ? 'Live telemetry bound' : 'Draft state · idle'}
          </span>
          <span className="pipeline-viz-mode-chip">
            {renderMode === 'webgl' ? 'WebGL 3D' : 'CSS 3D deck'}
          </span>
        </div>
      </header>

      <div className="pipeline-viz-toolbar">
        <div className="pipeline-viz-camera-controls" role="group" aria-label="3D camera controls">
          <button type="button" className="pipeline-viz-btn" onClick={() => adjustCamera({ yaw: -12 })} aria-label="Orbit left">
            ↺ Left
          </button>
          <button type="button" className="pipeline-viz-btn" onClick={() => adjustCamera({ yaw: 12 })} aria-label="Orbit right">
            ↻ Right
          </button>
          <button type="button" className="pipeline-viz-btn" onClick={() => adjustCamera({ zoom: 0.12 })} aria-label="Zoom in">
            + Zoom
          </button>
          <button type="button" className="pipeline-viz-btn" onClick={() => adjustCamera({ zoom: -0.12 })} aria-label="Zoom out">
            − Zoom
          </button>
          <button type="button" className="pipeline-viz-btn" onClick={resetCamera} aria-label="Reset view">
            Reset view
          </button>
        </div>
        <span className="pipeline-viz-camera-readout" aria-live="polite">
          Yaw {Math.round(camera.yaw)}° · Pitch {Math.round(camera.pitch)}° · {Math.round(camera.zoom * 100)}%
        </span>
      </div>

      <div
        ref={viewportRef}
        className={`pipeline-viz-viewport${isDragging ? ' pipeline-viz-viewport-dragging' : ''}`}
        tabIndex={0}
        role="application"
        aria-label="Interactive 3D pipeline camera viewport. Drag to orbit, scroll to zoom, or use arrow keys, plus, minus, and zero to reset."
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        onWheel={handleWheel}
        onDoubleClick={resetCamera}
        onKeyDown={handleViewportKeyDown}
      >
        <canvas
          ref={canvasRef}
          className={`pipeline-viz-canvas${renderMode === 'webgl' ? '' : ' pipeline-viz-canvas-hidden'}`}
          aria-hidden="true"
        />

        {renderMode === 'css3d' && (
          <div className="pipeline-viz-css3d-stage" aria-hidden="true">
            <div className="pipeline-viz-css3d-deck" style={{ transform: cssDeckTransform }}>
              {stages.map((stage) => {
                const heightPct = stage.status === 'completed'
                  ? 100
                  : stage.progressRatio !== null
                    ? Math.round(24 + stage.progressRatio * 76)
                    : stage.status === 'active'
                      ? 42
                      : stage.status === 'skipped' || stage.status === 'unavailable'
                        ? 14
                        : 24
                return (
                  <div
                    key={stage.key}
                    className={`pipeline-viz-node3d pipeline-viz-node3d-${stage.status}${stage.key === selectedStage ? ' pipeline-viz-node3d-selected' : ''}`}
                  >
                    <div className="pipeline-viz-node3d-column" style={{ height: `${heightPct}%` }} />
                    <span className="pipeline-viz-node3d-label">{stage.shortLabel}</span>
                  </div>
                )
              })}
            </div>
          </div>
        )}

        <div className="pipeline-viz-viewport-overlay" aria-hidden="true">
          <span>Drag to orbit · Scroll to zoom · Click stage to inspect</span>
        </div>
      </div>

      <div className="pipeline-viz-stage-rail" role="group" aria-label="Pipeline stages">
        {stages.map((stage, index) => (
          <button
            key={stage.key}
            type="button"
            className={`pipeline-viz-stage-chip pipeline-viz-stage-chip-${stage.status}${stage.key === selectedStage ? ' pipeline-viz-stage-chip-selected' : ''}`}
            aria-pressed={stage.key === selectedStage}
            onClick={() => focusStage(stage.key)}
          >
            <span className="pipeline-viz-stage-index" aria-hidden="true">{index + 1}</span>
            <span className="pipeline-viz-stage-name">{stage.shortLabel}</span>
            <span className="pipeline-viz-stage-state">{stage.statusLabel}</span>
          </button>
        ))}
      </div>

      <div className="pipeline-viz-inspector" aria-live="polite" data-selected-stage={selectedSnapshot.key}>
        <div className="pipeline-viz-inspector-head">
          <div>
            <h3>{selectedSnapshot.label}</h3>
            <p>{selectedSnapshot.description}</p>
          </div>
          <span className={`pipeline-viz-stage-pill pipeline-viz-stage-pill-${selectedSnapshot.status}`}>
            {selectedSnapshot.statusLabel}
          </span>
        </div>

        <dl className="pipeline-viz-metrics">
          <div>
            <dt>Progress</dt>
            <dd>
              {selectedSnapshot.processed !== null || selectedSnapshot.total !== null
                ? `${formatCount(selectedSnapshot.processed)} / ${formatCount(selectedSnapshot.total)}${selectedSnapshot.unit ? ` ${selectedSnapshot.unit}` : ''}`
                : selectedSnapshot.status === 'completed'
                  ? 'Reported complete'
                  : '—'}
              {selectedSnapshot.progressRatio !== null ? ` (${Math.round(selectedSnapshot.progressRatio * 100)}%)` : ''}
            </dd>
          </div>
          <div>
            <dt>Throughput</dt>
            <dd>{selectedSnapshot.throughputText ?? '—'}</dd>
          </div>
          <div>
            <dt>Elapsed / ETA</dt>
            <dd>
              {formatDuration(selectedSnapshot.elapsedSeconds)} / {formatDuration(selectedSnapshot.etaSeconds)}
            </dd>
          </div>
          <div>
            <dt>Clean / positive</dt>
            <dd>
              {selectedSnapshot.cleanFrames !== null || selectedSnapshot.positiveFrames !== null
                ? `${formatCount(selectedSnapshot.cleanFrames)} / ${formatCount(selectedSnapshot.positiveFrames)}`
                : selectedSnapshot.replacedFrames !== null
                  ? `${formatCount(selectedSnapshot.replacedFrames)} replaced`
                  : '—'}
            </dd>
          </div>
          <div>
            <dt>VRAM / device</dt>
            <dd>
              {selectedSnapshot.vramBytes !== null || selectedSnapshot.deviceLabel
                ? `${formatVram(selectedSnapshot.vramBytes)}${selectedSnapshot.deviceLabel ? ` · ${selectedSnapshot.deviceLabel}` : ''}`
                : '—'}
            </dd>
          </div>
          <div>
            <dt>Source</dt>
            <dd>
              {selectedSnapshot.source === 'v1-live'
                ? 'Live Stage 1 event'
                : selectedSnapshot.source === 'v2-snapshot'
                  ? 'API v2 snapshot'
                  : 'Workflow draft'}
            </dd>
          </div>
        </dl>

        {(selectedSnapshot.phase || selectedSnapshot.reason) && (
          <p className="pipeline-viz-note">
            {selectedSnapshot.phase ? <strong>{selectedSnapshot.phase}. </strong> : null}
            {selectedSnapshot.reason ?? ''}
          </p>
        )}

        {includesSubtitles && (
          <p className="pipeline-viz-note pipeline-viz-subtitle-note" role="note">
            Subtitle workflow ({mode.replaceAll('_', ' ')}) is a draft policy (auto → English). The backend does not emit separate subtitle stage telemetry, so no subtitle progress node is synthesized.
          </p>
        )}
      </div>
    </section>
  )
}

export default PipelineVisualizer3D
