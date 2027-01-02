/**
 * Frozen Stage 3 UI & Transient Store Contract for Nirmal Studio ("Optical Prism Darkroom").
 * Owned exclusively by the Master Systems Orchestrator. Do NOT modify inside Stage 3 worktrees.
 */

import type {
  CanonicalJobState,
  CoverageMode,
  FaceIdentityPayload,
  GpuAccelerationRung,
  GpuPreflightStatus,
  InstantFrameTier,
  LoraModulePayload,
  ManualBrushStroke,
  SpliceMode,
  TelemetryFrame,
  VramTier,
} from '../lib/telemetry_types'
import type { CoreConnection } from '../lib/coreClient'
import type { CompareMode, CompareRunSnapshot } from '../lib/compareRuns'
import type { OpticalThemeId, WorkflowMode } from '../scene/themes'
export type { OpticalThemeId, WorkflowMode }
import type {
  BatchSummaryView,
  ConvertSettings,
  OutputSettings,
  PerformanceMode,
  SubtitleWorkflowSettings,
  UpscaleSettings,
} from '../components/upscale/types'
import type { RestorationSettingsSubset } from '../lib/upscaleApiV2'

export type BottomDrawerId = 'none' | 'queue' | 'problems' | 'terminal'
export type ZoomPreset = 'fit' | 1 | 2 | 4
export type SensitivityLevel = 'low' | 'balanced' | 'aggressive'
export type InstantFrameHudPhase = 'idle' | 'source' | 'tier1_fast' | 'tier2_temporal' | 'error'

export interface ExternalStore<TState> {
  getState: () => TState
  setState: (partial: Partial<TState> | ((prev: TState) => Partial<TState>)) => void
  subscribe: (listener: (state: TState, prev: TState) => void) => () => void
}

export interface MediaBinItem {
  id: string
  path: string
  name: string
  mediaKind: 'video' | 'image'
  width: number
  height: number
  fps: number | null
  frameCount: number
  durationSeconds: number | null
  codec: string | null
  thumbnailUrl: string | null
  sizeBytes: number | null
}

export interface SpanHeatmapEntry {
  spanId: string
  startFrame: number
  endFrame: number
  kind: 'mosaic' | 'blur' | 'face_mosaic' | 'manual'
  confidence: number
  included: boolean
  reviewBadge?: string | null
}

export interface ProblemDiagnosticItem {
  id: string
  severity: 'info' | 'warning' | 'error'
  stage: string
  title: string
  detail: string
  remedy: string
  frameIndex?: number | null
  actionLabel?: string | null
}

export interface OvernightModeConfig {
  enabled: boolean
  postQueueAction: 'none' | 'notify' | 'open_folder' | 'sleep'
  countdownSeconds: number
}

export interface StageViewportState {
  activeMedia: MediaBinItem | null
  mediaBin: MediaBinItem[]
  zoom: number
  zoomPreset: ZoomPreset
  panX: number
  panY: number
  compareEnabled: boolean
  compareMode: CompareMode
  splitCurtainX: number // normalized [0, 1]
  loupeEnabled: boolean
  loupeX: number // normalized [0, 1]
  loupeY: number // normalized [0, 1]
  loupeZoom: number
  paintActive: boolean
  brushRadiusPx: number
  brushErase: boolean
  propagateMode: 'none' | 'bbox_track' | 'optical_flow'
  manualStrokes: ManualBrushStroke[]
  cropBox: [number, number, number, number] | null
  instantPhase: InstantFrameHudPhase
  livePreviewUrl: string | null
  livePreviewTier: InstantFrameTier | null
  livePreviewElapsedMs: number | null
  pinnedSnapshotA: CompareRunSnapshot | null
  pinnedSnapshotB: CompareRunSnapshot | null
}

export interface TimelineScrubState {
  currentFrame: number
  currentTimeSeconds: number
  totalFrames: number
  fps: number
  durationSeconds: number
  isPlaying: boolean
  isScrubbing: boolean
  trimInFrame: number
  trimOutFrame: number
  spans: SpanHeatmapEntry[]
  selectedSpanId: string | null
}

export interface LiveTelemetryState {
  gpuPreflight: GpuPreflightStatus | null
  activeRung: GpuAccelerationRung | null
  vramTier: VramTier | null
  telemetryFrame: TelemetryFrame | null
  jobState: CanonicalJobState
  isInferring: boolean
  allowDiagnosticCpuFallback: boolean
  problems: ProblemDiagnosticItem[]
}

export interface QueueWorkspaceState {
  workflowMode: WorkflowMode
  coverageMode: CoverageMode
  sensitivity: SensitivityLevel
  spliceMode: SpliceMode
  performanceMode: PerformanceMode
  strictAutoRevert: boolean
  restoration: RestorationSettingsSubset
  faceIdentity: FaceIdentityPayload
  loraModules: LoraModulePayload[]
  upscale: UpscaleSettings
  subtitle: SubtitleWorkflowSettings
  convert: ConvertSettings
  output: OutputSettings
  batches: BatchSummaryView[]
  overnight: OvernightModeConfig
  activeBottomDrawer: BottomDrawerId
}

export interface ThemeWorkspaceState {
  theme: OpticalThemeId
  leftBinOpen: boolean
  leftBinWidthPx: number
  rightDeckWidthPx: number
  bottomDrawerHeightPx: number
  modelHubOpen: boolean
  preferencesOpen: boolean
  /** Full-canvas Terminal workspace. Session-only: never written to storage. */
  terminalOpen: boolean
}

export interface OpticalStageProps {
  connection: CoreConnection
  workflowMode: WorkflowMode
  className?: string
}

export interface TimelineStripProps {
  connection: CoreConnection
  isStillImage: boolean
  activeDrawer: BottomDrawerId
  onSelectDrawer: (drawer: BottomDrawerId) => void
  className?: string
}

export interface SpecialistDeckProps {
  connection: CoreConnection
  workflowMode: WorkflowMode
  onStartRestoreNow?: () => void
  onAddToQueue?: () => void
  onOpenModelHub?: () => void
  className?: string
}

export interface OvernightQueueDrawerProps {
  connection: CoreConnection
  open: boolean
  onClose: () => void
  onOpenOutputFile?: (path: string) => void
}

export interface ProblemFinderDrawerProps {
  open: boolean
  onClose: () => void
  onJumpToFrame?: (frameIndex: number) => void
}

export interface LiveTerminalDrawerProps {
  connection: CoreConnection
  open: boolean
  onClose: () => void
}
