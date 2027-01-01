import { licenseAccepted } from '../lib/licenseAcceptance'
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ChangeEvent,
  type DragEvent,
  type FormEvent,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
} from 'react'
import { convertFileSrc, isTauri } from '@tauri-apps/api/core'
import type { CoreConnection } from '../lib/coreClient'
import {
  DEFAULT_RESTORATION_SETTINGS_V2,
  identifyArtifactAtPoint,
  sampleVideoArtifacts,
  type ArtifactSampleReport,
  type RestorationSettingsSubset,
} from '../lib/upscaleApiV2'
import {
  PRESET_FAMILY_MAP,
  SPLICE_MODES,
  createDefaultConvertSettings,
  createDefaultOutputSettings,
  createDefaultSubtitleWorkflowSettings,
  createDefaultUpscaleSettings,
  type ConvertSettings,
  type DraftSourceItem,
  type OutputSettings,
  type SpliceMode,
  type SubtitleWorkflowSettings,
  type UpscaleMode,
  type UpscaleSettings,
} from './upscale/types'
import { MEDIA_ACCEPT, extractBaseName, extractVideoExtension } from './MediaDropzone'
import {
  BUILTIN_CONVERT_PROFILES,
  BUILTIN_STUDIO_PROFILES,
  OUTPUT_CODECS,
  OUTPUT_CONTAINERS,
  QUALITY_PRESETS,
  QUANTIZATIONS,
  RESCUE_MODES,
  RESTORATION_MODEL_IDS,
  SCALE_FACTORS,
  SENSITIVITIES,
  SUBTITLE_DEVICES,
  buildProfileFromDraft,
  createStudioProfileId,
  deleteCustomProfile,
  loadCustomProfiles,
  resolveModeFromToggles,
  saveCustomProfile,
  togglesFromMode,
  toggleStageInMode,
  type StudioProfile,
  type StudioStageId,
} from '../lib/studioProfiles'
import {
  cancelPreviewRequest,
  probeVideoPreview,
  renderPreviewFrame,
  requestPlayableMediaStream,
  type PreviewConvertEstimate,
  type PreviewDemosaicParams,
  type PreviewMediaStreamMode,
  type PreviewUpscaleParams,
  type PreviewVideoInfo,
} from '../lib/previewClient'
import {
  isStudioLayoutId,
  loadStudioLayout,
  type StudioLayoutId,
} from '../lib/studioLayouts'
import { ConvertStageCard, formatBytes } from './ConvertStageCard'
import { ArtifactTypePickerModal } from './ArtifactTypePickerModal'
import { MosaicSpanTrack } from './MosaicSpanTrack'
import {
  RestorationSpecialistsPanel,
  formatRestorationSummary,
  getRestorationBlockers,
  type IdentityAnchorMode,
  type PerformanceMode,
  type RestorationGpuReadiness,
  type RestorationSpecialistsValue,
} from './RestorationSpecialistsPanel'

const AUTO_RENDER_DEBOUNCE_MS = 350
const ORIGINAL_DEBOUNCE_MS = 150
const SPLIT_MIN = 0
const SPLIT_MAX = 100
const MAX_STREAM_RETRIES = 2
const STREAM_POLL_INITIAL_INTERVAL_MS = 900
const STREAM_POLL_MAX_INTERVAL_MS = 10_000
const BROWSER_NATIVE_EXTENSIONS = new Set(['mp4', 'webm', 'm4v'])
const NON_NATIVE_EXTENSIONS = new Set(['mkv', 'ts', 'm2ts', 'avi', 'mov', 'wmv', 'flv'])
const ZOOM_LEVELS = [100, 200, 400] as const
type ZoomLevel = (typeof ZOOM_LEVELS)[number]
type ViewMode = 'player' | 'split' | 'side' | 'original' | 'rendered'
const VIEW_MODES: readonly { id: ViewMode; label: string }[] = [
  { id: 'player', label: 'Video' },
  { id: 'split', label: 'Split' },
  { id: 'side', label: 'Side-by-Side' },
  { id: 'original', label: 'Original' },
  { id: 'rendered', label: 'Rendered' },
]

export function getNativeReferenceFacePath(file: File): string | null {
  const path = (file as File & { path?: unknown }).path
  return typeof path === 'string' && path.trim().length > 0 ? path : null
}

export interface ProStudioWorkspaceProps {
  sources: DraftSourceItem[]
  mode: UpscaleMode
  upscaleSettings: UpscaleSettings
  restorationSettings: RestorationSettingsSubset
  subtitleWorkflow: SubtitleWorkflowSettings
  outputSettings: OutputSettings
  performanceMode?: PerformanceMode
  onPerformanceModeChange?: (mode: PerformanceMode) => void
  onIdentityAnchorModeChange?: (mode: IdentityAnchorMode) => void
  restorationGpuReadiness?: RestorationGpuReadiness | null
  onPickReferenceFace?: () => void
  convertEnabled?: boolean
  convertSettings?: ConvertSettings
  availableVideoEncoders?: string[] | null
  connection: CoreConnection
  canSubmit: boolean
  submitBlocker: string | null
  onBrowseFiles: () => void
  onBrowseFolder: () => void
  onAddPaths: (paths: string[], kind: 'file' | 'directory') => void
  onRemoveSource: (id: string) => void
  onClearSources: () => void
  onApplyProfile: (profile: StudioProfile) => void
  onModeChange: (mode: UpscaleMode) => void
  onUpscaleSettingsChange: (settings: UpscaleSettings) => void
  onRestorationSettingsChange: (settings: RestorationSettingsSubset) => void
  onSubtitleWorkflowChange: (settings: SubtitleWorkflowSettings) => void
  onOutputSettingsChange: (settings: OutputSettings) => void
  onConvertToggle?: (enabled: boolean) => void
  onConvertSettingsChange?: (settings: ConvertSettings) => void
  onBrowseOutputRoot: () => void
  onStartSingle: () => void
  onSubmitBatch: () => void
  onOpenQueue?: () => void
  onOpenScan?: () => void
  onOpenModels?: () => void
  spanTrackSlot?: ReactNode
  activeScanJobId?: string | null
  readyRestorationModels?: readonly string[]
  readyUpscaleModels?: readonly string[]
}

interface ProbeState {
  status: 'idle' | 'offline' | 'loading' | 'ready' | 'error'
  info: PreviewVideoInfo | null
  message: string | null
}

interface FrameState {
  status: 'idle' | 'loading' | 'ready' | 'error'
  frameIndex: number | null
  original: string | null
  rendered: string | null
  renderMs: number | null
  activeModelId: string | null
  stagesApplied: string[]
  sharpnessDeltaPct: number | null
  subtitleText: string | null
  subtitleLanguage: string | null
  convertEstimate: PreviewConvertEstimate | null
  /** Render settings key the rendered frame was produced with, used to flag stale renders. */
  renderedKey: string | null
  message: string | null
}

interface MediaStreamState {
  status: 'idle' | 'loading' | 'preparing' | 'ready' | 'error'
  url: string | null
  transcoded: boolean
  mode?: PreviewMediaStreamMode
  message: string | null
}

interface NativeMeta {
  path: string
  width: number
  height: number
}

const IDLE_PROBE: ProbeState = { status: 'idle', info: null, message: null }
const EMPTY_MEDIA_STREAM: MediaStreamState = { status: 'idle', url: null, transcoded: false, message: null }
const EMPTY_FRAME: FrameState = {
  status: 'idle',
  frameIndex: null,
  original: null,
  rendered: null,
  renderMs: null,
  activeModelId: null,
  stagesApplied: [],
  sharpnessDeltaPct: null,
  subtitleText: null,
  subtitleLanguage: null,
  convertEstimate: null,
  renderedKey: null,
  message: null,
}

interface SelectOption {
  value: string
  label: string
}

const RESTORATION_MODEL_OPTIONS: SelectOption[] = [
  { value: 'kiyo-v4', label: 'Fast kiyo-v4 · ~150 MB' },
  { value: 'kiyo-ltx-v1.2', label: 'Cinema kiyo-ltx-v1.2 · 22B' },
]
const RESCUE_OPTIONS: SelectOption[] = [
  { value: 'auto_guided', label: 'Auto-guided' },
  { value: 'direct_diffusion', label: 'Direct diffusion' },
  { value: 'two_stage', label: 'Two-stage' },
]
const SENSITIVITY_OPTIONS: SelectOption[] = [
  { value: 'normal', label: 'Normal' },
  { value: 'high', label: 'High' },
]
const QUANTIZATION_OPTIONS: SelectOption[] = [
  { value: 'auto', label: 'Auto' },
  { value: 'fp8', label: 'FP8' },
  { value: 'int8', label: 'INT8' },
  { value: 'nf4', label: 'NF4' },
  { value: 'none', label: 'None (full precision)' },
]
const UPSCALE_MODEL_OPTIONS: SelectOption[] = [
  { value: 'auto', label: 'Auto (best for this GPU)' },
  { value: 'fast.span', label: '4× SPAN' },
  { value: 'fast.realplksr', label: '4× RealPLKSR' },
  { value: 'fast.realesrgan-x4plus', label: '4× Real-ESRGAN x4plus' },
]
const SCALE_OPTIONS: SelectOption[] = SCALE_FACTORS.map((value) => ({ value: String(value), label: `${formatScale(value)}×` }))
const QUALITY_OPTIONS: SelectOption[] = [
  { value: 'fast', label: 'Fast' },
  { value: 'balanced', label: 'Balanced' },
  { value: 'detail', label: 'Detail' },
]
const UPSCALE_PRECISION_OPTIONS: SelectOption[] = [
  { value: 'auto', label: 'Auto' },
  { value: 'fp16', label: 'FP16 (faster, lower VRAM)' },
  { value: 'fp32', label: 'FP32 (full precision)' },
]
const SUBTITLE_TASK_OPTIONS: SelectOption[] = [
  { value: 'auto', label: 'Auto → English' },
  { value: 'transcribe', label: 'Transcribe source language' },
  { value: 'translate', label: 'Translate to English' },
]
const SUBTITLE_DEVICE_OPTIONS: SelectOption[] = [
  { value: 'auto', label: 'Auto' },
  { value: 'cuda', label: 'CUDA GPU' },
  { value: 'cpu', label: 'CPU' },
]
const WHISPER_MODEL_OPTIONS: SelectOption[] = [
  { value: 'faster-whisper-small', label: 'Small · ~485 MB (default, balanced)' },
  { value: 'faster-whisper-tiny', label: 'Tiny · ~75 MB (fastest draft)' },
  { value: 'faster-whisper-base', label: 'Base · ~145 MB (fast)' },
  { value: 'faster-whisper-medium', label: 'Medium · ~1.5 GB (high accuracy)' },
  { value: 'faster-whisper-large-v3-turbo', label: 'Large v3 Turbo · ~1.6 GB (best MIT)' },
]
const OUTPUT_ENCODER_VALUES = ['auto', 'nvenc', 'cpu'] as const
type OutputEncoderPreference = (typeof OUTPUT_ENCODER_VALUES)[number]
const ENCODER_OPTIONS: SelectOption[] = [
  { value: 'auto', label: 'Auto (NVENC / CPU)' },
  { value: 'nvenc', label: 'NVIDIA NVENC' },
  { value: 'cpu', label: 'CPU Software' },
]

const CONTAINER_OPTIONS: SelectOption[] = [
  { value: 'auto', label: 'Auto' },
  { value: 'mkv', label: 'MKV' },
  { value: 'mp4', label: 'MP4' },
]
const CODEC_OPTIONS: SelectOption[] = [
  { value: 'h264', label: 'H.264' },
  { value: 'hevc', label: 'HEVC' },
  { value: 'av1', label: 'AV1' },
]
const SPLICE_MODE_OPTIONS: SelectOption[] = [
  { value: 'auto', label: 'Auto (Smart GOP with safe fallback)' },
  { value: 'smart_gop', label: 'Smart GOP only (fail if ineligible)' },
  { value: 'full_reencode', label: 'Full re-encode' },
]
const SPLICE_HELPER_COPY = 'Stream-copies untouched clean GOPs bit-exact on Demosaic / Restore modes; upscaling feeds lossless RGB24 directly.'

function getSpliceModeNote(mode: UpscaleMode, scaleFactor: number): string | null {
  if (mode === 'restore_then_upscale' || mode === 'restore_then_upscale_and_subtitle') {
    return `Zero-Intermediate Direct RGB24 Feed (zero intermediate encode); final ${formatScale(scaleFactor)}× output encodes at target resolution.`
  }
  if (mode === 'upscale_only' || mode === 'upscale_only_and_subtitle') {
    return 'Upscaling encodes at target resolution (no packet copy); restore_then_upscale uses Zero-Intermediate Direct RGB24 Feed (zero intermediate encode).'
  }
  return null
}

export function ProStudioWorkspace(props: ProStudioWorkspaceProps) {
  const {
    sources,
    mode,
    upscaleSettings,
    restorationSettings,
    subtitleWorkflow,
    outputSettings,
    performanceMode: performanceModeProp,
    onPerformanceModeChange,
    onIdentityAnchorModeChange,
    restorationGpuReadiness = null,
    onPickReferenceFace,
    convertEnabled: convertEnabledProp,
    convertSettings: convertSettingsProp,
    availableVideoEncoders = null,
    connection,
    canSubmit,
    submitBlocker,
    onBrowseFiles,
    onBrowseFolder,
    onAddPaths,
    onRemoveSource,
    onClearSources,
    onApplyProfile,
    onModeChange,
    onUpscaleSettingsChange,
    onRestorationSettingsChange,
    onSubtitleWorkflowChange,
    onOutputSettingsChange,
    onConvertToggle,
    onConvertSettingsChange,
    onBrowseOutputRoot,
    onStartSingle,
    onSubmitBatch,
    spanTrackSlot,
    activeScanJobId,
    readyRestorationModels,
    readyUpscaleModels,
  } = props

  const desktopShell = typeof window !== 'undefined' && isTauri()
  const [dragging, setDragging] = useState(false)
  const [dropNotice, setDropNotice] = useState<string | null>(null)
  const [pasteOpen, setPasteOpen] = useState(false)
  const [pastePath, setPastePath] = useState('')
  const [browserUrl, setBrowserUrl] = useState<string | null>(null)
  const [nativeMeta, setNativeMeta] = useState<NativeMeta | null>(null)
  const fileInputRef = useRef<HTMLInputElement | null>(null)
  const onAddPathsRef = useRef(onAddPaths)

  const [probe, setProbe] = useState<ProbeState>(IDLE_PROBE)
  const [frame, setFrame] = useState<FrameState>(EMPTY_FRAME)
  const [frameIndex, setFrameIndex] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [autoRender, setAutoRender] = useState(false)
  const [splitPercent, setSplitPercent] = useState(50)
  const [viewMode, setViewMode] = useState<ViewMode>('player')
  const [zoom, setZoom] = useState<ZoomLevel>(100)
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 })
  const [isPanning, setIsPanning] = useState(false)
  const [isFullscreen, setIsFullscreen] = useState(false)
  const [activeLayout, setActiveLayout] = useState<StudioLayoutId>(() => loadStudioLayout())
  const [oledDrawerOpen, setOledDrawerOpen] = useState(false)
  const frameSeqRef = useRef(0)
  const frameAbortRef = useRef<AbortController | null>(null)
  const activePreviewRequestIdRef = useRef<string | null>(null)
  const previewReqCounterRef = useRef(0)
  const connectionRef = useRef(connection)
  const mediaStreamAbortRef = useRef<AbortController | null>(null)
  const mediaStreamSeqRef = useRef(0)
  const streamRetryCountRef = useRef(0)
  const panDragRef = useRef<{
    pointerId: number
    startClientX: number
    startClientY: number
    startPanX: number
    startPanY: number
  } | null>(null)
  const didPanMoveRef = useRef(false)
  const wipeDraggingRef = useRef(false)
  const wipePercentRef = useRef(50)
  const wipeOverlayRef = useRef<HTMLDivElement | null>(null)
  const wipeHandleRef = useRef<HTMLDivElement | null>(null)
  const videoRef = useRef<HTMLVideoElement | null>(null)
  const wantPlayRef = useRef(false)
  const monitorStageRef = useRef<HTMLDivElement | null>(null)
  const mediaBoxRef = useRef<HTMLDivElement | null>(null)
  const [mediaBoxSize, setMediaBoxSize] = useState<{ width: number; height: number } | null>(null)

  const [pickBlurMode, setPickBlurMode] = useState(false)
  const [pickLoading, setPickLoading] = useState(false)
  const [pickedHighlight, setPickedHighlight] = useState<{
    artifactType: string
    label: string
    confidence: number | null
    box: [number, number, number, number] | null
    frameWidth: number
    frameHeight: number
    frameIndex: number
  } | null>(null)
  const [pickToast, setPickToast] = useState<{
    kind: 'matched' | 'miss' | 'error'
    message: string
    canOpenPicker: boolean
    manualTarget?: {
      xNorm: number
      yNorm: number
      frameWidth: number
      frameHeight: number
      frameIndex: number
    }
  } | null>(null)
  const pickAbortRef = useRef<AbortController | null>(null)
  const pickSeqRef = useRef(0)

  const [customProfiles, setCustomProfiles] = useState<StudioProfile[]>([])
  const [saveOpen, setSaveOpen] = useState(false)
  const [saveName, setSaveName] = useState('')
  const [saveError, setSaveError] = useState<string | null>(null)
  const [ltxAckLocal, setLtxAckLocal] = useState(() => licenseAccepted())
  const [localPerformanceMode, setLocalPerformanceMode] = useState<PerformanceMode>('balanced')
  const [identityAnchorMode, setIdentityAnchorMode] = useState<IdentityAnchorMode>(() =>
    restorationSettings.reference_face_path ? 'custom_reference' : 'auto_closeups',
  )
  const [referenceFacePreviewUrl, setReferenceFacePreviewUrl] = useState<string | null>(null)
  const refFaceInputRef = useRef<HTMLInputElement | null>(null)

  const [artifactSample, setArtifactSample] = useState<{
    status: 'idle' | 'loading' | 'ready' | 'error'
    report: ArtifactSampleReport | null
    error: string | null
  }>({ status: 'idle', report: null, error: null })
  const [artifactPickerOpen, setArtifactPickerOpen] = useState(false)
  const artifactAbortRef = useRef<AbortController | null>(null)
  const artifactSeqRef = useRef(0)
  const autoOpenedForPathRef = useRef<string | null>(null)

  useEffect(() => {
    return () => {
      if (referenceFacePreviewUrl?.startsWith('blob:')) URL.revokeObjectURL(referenceFacePreviewUrl)
    }
  }, [referenceFacePreviewUrl])

  useEffect(() => {
    if (restorationSettings.reference_face_path != null) return
    setReferenceFacePreviewUrl(null)
    if (!restorationSettings.face_identity_lock_enabled) {
      setIdentityAnchorMode('auto_closeups')
      onIdentityAnchorModeChange?.('auto_closeups')
    }
  }, [
    onIdentityAnchorModeChange,
    restorationSettings.face_identity_lock_enabled,
    restorationSettings.reference_face_path,
  ])

  useEffect(() => {
    onAddPathsRef.current = onAddPaths
  }, [onAddPaths])

  // Native Tauri drag-and-drop gives full local paths. The listener is disposed on unmount,
  // including when registration resolves after the component has already been torn down.
  useEffect(() => {
    if (!desktopShell) return
    let active = true
    let unlisten: (() => void) | null = null

    void import('@tauri-apps/api/webview')
      .then(async ({ getCurrentWebview }) => {
        if (!active) return
        const dispose = await getCurrentWebview().onDragDropEvent((event) => {
          if (!active) return
          const payload = event.payload
          if (payload.type === 'enter' || payload.type === 'over') {
            setDragging(true)
          } else if (payload.type === 'leave') {
            setDragging(false)
          } else if (payload.type === 'drop') {
            setDragging(false)
            const droppedPaths = payload.paths.filter((path) => path.trim().length > 0)
            if (droppedPaths.length > 0) {
              onAddPathsRef.current(droppedPaths, 'file')
              setDropNotice(`Added ${droppedPaths.length} dropped ${droppedPaths.length === 1 ? 'item' : 'items'} from Explorer.`)
            }
          }
        })
        if (!active) {
          dispose()
        } else {
          unlisten = dispose
        }
      })
      .catch(() => {
        // Browse and paste controls remain available if the webview drag API is unavailable.
      })

    return () => {
      active = false
      if (unlisten) {
        unlisten()
        unlisten = null
      }
    }
  }, [desktopShell])

  useEffect(() => {
    setCustomProfiles(loadCustomProfiles())
  }, [])

  useEffect(() => {
    if (typeof window === 'undefined') return
    const handleLayoutChanged = (event: Event) => {
      const detail = (event as CustomEvent<{ layoutId?: unknown }>).detail
      if (detail && isStudioLayoutId(detail.layoutId)) {
        setActiveLayout(detail.layoutId)
      } else {
        setActiveLayout(loadStudioLayout())
      }
    }
    window.addEventListener('nirmal:layout-changed', handleLayoutChanged)
    return () => window.removeEventListener('nirmal:layout-changed', handleLayoutChanged)
  }, [])

  useEffect(() => {
    if (activeLayout !== 'oled-focus') {
      setOledDrawerOpen(false)
    }
  }, [activeLayout])

  useEffect(() => {
    connectionRef.current = connection
  }, [connection])

  useEffect(() => () => {
    frameAbortRef.current?.abort()
    const activeId = activePreviewRequestIdRef.current
    activePreviewRequestIdRef.current = null
    if (activeId && connectionRef.current.connected) {
      void cancelPreviewRequest(connectionRef.current, activeId)
    }
    mediaStreamAbortRef.current?.abort()
    artifactAbortRef.current?.abort()
    pickAbortRef.current?.abort()
  }, [])

  useEffect(() => {
    if (typeof document === 'undefined') return
    const handleFullscreenChange = () => {
      setIsFullscreen(Boolean(document.fullscreenElement && document.fullscreenElement === monitorStageRef.current))
    }
    document.addEventListener('fullscreenchange', handleFullscreenChange)
    return () => document.removeEventListener('fullscreenchange', handleFullscreenChange)
  }, [])

  useEffect(() => {
    return () => {
      if (browserUrl) URL.revokeObjectURL(browserUrl)
    }
  }, [browserUrl])

  const [localConvertSettings, setLocalConvertSettings] = useState<ConvertSettings>(createDefaultConvertSettings)
  const [mediaStream, setMediaStream] = useState<MediaStreamState>(EMPTY_MEDIA_STREAM)
  const [playbackRate, setPlaybackRate] = useState<number>(1)
  const [muted, setMuted] = useState<boolean>(false)
  const [instantDeblur, setInstantDeblur] = useState<boolean>(false)
  const [instantFaceOverride, setInstantFaceOverride] = useState<boolean | null>(null)
  const [instantSubtitleOverride, setInstantSubtitleOverride] = useState<boolean | null>(null)
  const [renderElapsedSec, setRenderElapsedSec] = useState<number>(0)
  const convertSettings = convertSettingsProp ?? localConvertSettings
  const handleConvertSettingsChange = (next: ConvertSettings) => {
    setLocalConvertSettings(next)
    onConvertSettingsChange?.(next)
  }
  const primarySource = sources.find((item) => item.kind === 'file') ?? null
  const primaryPath = primarySource?.path ?? null
  const stages = useMemo(() => togglesFromMode(mode), [mode])
  const convertActive = Boolean(convertEnabledProp ?? stages.convert ?? (mode === 'convert_only' || mode === 'convert_and_subtitle'))
  const convertOnlyVisual = convertActive && !stages.demosaic && !stages.upscale && !instantDeblur && !(instantFaceOverride ?? Boolean(restorationSettings.face_enhancement_enabled)) && !(instantSubtitleOverride ?? stages.subtitles)
  const effectiveFaceInstant = instantFaceOverride ?? Boolean(restorationSettings.face_enhancement_enabled)
  const effectiveSubtitleInstant = instantSubtitleOverride ?? stages.subtitles
  const hasVisualStage =
    stages.demosaic
    || stages.upscale
    || convertOnlyVisual
    || instantDeblur
    || effectiveFaceInstant
    || effectiveSubtitleInstant
  const info = probe.status === 'ready' ? probe.info : null
  const coreReady = connection.connected && info !== null
  const maxFrame = info ? Math.max(0, info.frameCount - 1) : 0
  const nativePlayableContainer = isBrowserNativeContainer(primaryPath, info)
  const rawFallbackAssetSource = primaryPath ? (desktopShell ? convertFileSrc(primaryPath) : browserUrl) : null
  const fallbackAssetSource = nativePlayableContainer ? rawFallbackAssetSource : null
  const nativeSource = mediaStream.url
    ?? (
      mediaStream.status === 'error'
        ? (nativePlayableContainer ? fallbackAssetSource : null)
        : !connection.connected
          ? rawFallbackAssetSource
          : nativePlayableContainer
            ? fallbackAssetSource
            : null
    )
  const showRenderedFrame = coreReady && frame.original !== null
  const showingVideo = !showRenderedFrame || viewMode === 'player' || playing
  const hasNativePlayer = nativeSource !== null
  const streamPreparing = Boolean(
    showingVideo
    && primaryPath
    && connection.connected
    && (mediaStream.status === 'loading' || mediaStream.status === 'preparing')
    && !nativeSource,
  )
  const scaleFactor = scaleFactorOf(upscaleSettings.scale)
  const pipelineLabel = useMemo(() => pipelineModeLabel(mode, scaleFactor), [mode, scaleFactor])

  useEffect(() => {
    if (activeLayout === 'dual-bay' && primarySource !== null && frame.rendered !== null) {
      setViewMode('side')
    }
  }, [activeLayout, primarySource, frame.rendered])

  useEffect(() => {
    if (zoom <= 100) {
      setPan((prev) => (prev.x === 0 && prev.y === 0 ? prev : { x: 0, y: 0 }))
    }
  }, [zoom])

  useEffect(() => {
    setPan({ x: 0, y: 0 })
    setIsPanning(false)
    panDragRef.current = null
    didPanMoveRef.current = false
  }, [primaryPath])

  const syncFrameFromVideo = useCallback((video: HTMLVideoElement) => {
    const fps = info?.fps ?? 0
    if (fps > 0 && Number.isFinite(video.currentTime)) {
      const nextFrame = clampFrame(Math.round(video.currentTime * fps), maxFrame)
      setFrameIndex((previous) => (previous === nextFrame ? previous : nextFrame))
    }
  }, [info?.fps, maxFrame])

  const seekVideoToFrame = useCallback((targetFrame: number) => {
    const video = videoRef.current
    if (!video || !info || info.fps <= 0) return
    const targetTime = targetFrame / info.fps
    if (Number.isFinite(targetTime) && Math.abs(video.currentTime - targetTime) > 0.5 / info.fps) {
      try {
        video.currentTime = targetTime
      } catch {
        // Ignore seek before metadata loads; onLoadedMetadata applies the initial frame seek.
      }
    }
  }, [info])

  useEffect(() => {
    pickAbortRef.current?.abort()
    pickSeqRef.current += 1
    setPickBlurMode(false)
    setPickLoading(false)
    setPickedHighlight(null)
    setPickToast(null)
  }, [primaryPath])

  useEffect(() => {
    if (stages.demosaic || instantDeblur) return
    pickAbortRef.current?.abort()
    setPickBlurMode(false)
    setPickLoading(false)
    setPickedHighlight(null)
    setPickToast(null)
  }, [stages.demosaic, instantDeblur])

  useEffect(() => {
    if (frame.status !== 'loading') {
      setRenderElapsedSec(0)
      return
    }
    const startedAt = Date.now()
    setRenderElapsedSec(0)
    const interval = window.setInterval(() => {
      setRenderElapsedSec(Math.max(1, Math.floor((Date.now() - startedAt) / 1000)))
    }, 1000)
    return () => window.clearInterval(interval)
  }, [frame.status])

  useEffect(() => {
    if (typeof ResizeObserver === 'undefined') return
    const node = mediaBoxRef.current
    if (!node) return
    const applySize = (width: number, height: number) => {
      if (width > 0 && height > 0) {
        setMediaBoxSize((prev) =>
          prev && Math.abs(prev.width - width) < 1 && Math.abs(prev.height - height) < 1
            ? prev
            : { width, height },
        )
      }
    }
    applySize(node.clientWidth, node.clientHeight)
    const observer = new ResizeObserver((entries) => {
      const entry = entries[0]
      if (entry) {
        applySize(entry.contentRect.width, entry.contentRect.height)
      } else {
        applySize(node.clientWidth, node.clientHeight)
      }
    })
    observer.observe(node)
    return () => observer.disconnect()
  }, [primaryPath, showingVideo, viewMode, zoom])

  const rawBlurBackend = restorationSettings.blur_backend
  const safeBlurBackend: 'auto' | 'restormer_defocus' | 'restormer_motion' =
    rawBlurBackend === 'restormer_defocus' || rawBlurBackend === 'restormer_motion'
      ? rawBlurBackend
      : 'auto'
  const rawFaceBackend = restorationSettings.face_backend
  const safeFaceBackend: 'auto' | 'codeformer' | 'gfpgan' =
    rawFaceBackend === 'codeformer' || rawFaceBackend === 'gfpgan' ? rawFaceBackend : 'auto'
  const safeSubtitleTask: 'transcribe' | 'translate' =
    subtitleWorkflow.task === 'translate' ? 'translate' : 'transcribe'

  const demosaicParams: PreviewDemosaicParams = useMemo(() => ({
    enabled: stages.demosaic,
    modelId: restorationSettings.model_id,
    rescueMode: restorationSettings.rescue_mode,
    sensitivity: restorationSettings.sensitivity,
    quantization: restorationSettings.quantization,
  }), [
    stages.demosaic,
    restorationSettings.model_id,
    restorationSettings.rescue_mode,
    restorationSettings.sensitivity,
    restorationSettings.quantization,
  ])
  const upscaleParams: PreviewUpscaleParams = useMemo(() => ({
    enabled: stages.upscale,
    modelId: upscaleSettings.model_id,
    family: upscaleSettings.family,
    preset: upscaleSettings.quality_preset,
    scaleFactor,
  }), [stages.upscale, upscaleSettings.model_id, upscaleSettings.family, upscaleSettings.quality_preset, scaleFactor])
  const activeHighlight = pickedHighlight && pickedHighlight.frameIndex === frameIndex ? pickedHighlight : null
  const activeRoiBox = useMemo(() => normalizedRoiBoxFromHighlight(activeHighlight), [activeHighlight])
  // Complete cache key covering every setting sent in PreviewFrameRequest.
  const renderKey = useMemo(() => buildRenderCacheKey({
    demosaic: {
      enabled: demosaicParams.enabled,
      modelId: demosaicParams.modelId,
      rescueMode: demosaicParams.rescueMode,
      sensitivity: demosaicParams.sensitivity,
      quantization: demosaicParams.quantization,
      strength: restorationSettings.ltx_strength ?? 1.05,
    },
    upscale: {
      enabled: upscaleParams.enabled,
      modelId: upscaleParams.modelId,
      family: upscaleParams.family,
      preset: upscaleParams.preset,
      scaleFactor: upscaleParams.scaleFactor,
    },
    blur: { enabled: instantDeblur, backend: safeBlurBackend },
    face: { enabled: effectiveFaceInstant, backend: safeFaceBackend },
    subtitle: {
      enabled: effectiveSubtitleInstant,
      checkpoint: subtitleWorkflow.checkpoint,
      task: safeSubtitleTask,
    },
    roiBox: activeRoiBox,
    convertSettings: convertOnlyVisual ? convertSettings : null,
  }), [
    demosaicParams,
    restorationSettings.ltx_strength,
    upscaleParams,
    instantDeblur,
    safeBlurBackend,
    effectiveFaceInstant,
    safeFaceBackend,
    effectiveSubtitleInstant,
    subtitleWorkflow.checkpoint,
    safeSubtitleTask,
    activeRoiBox,
    convertOnlyVisual,
    convertSettings,
  ])
  const renderedStale = frame.rendered !== null && frame.renderedKey !== renderKey

  const runArtifactSample = useCallback(async (
    targetPath: string,
    options: { numSamples?: number; seed?: number; autoOpenModal?: boolean } = {},
  ) => {
    if (!targetPath || !connection.connected || connection.port === null || !connection.sessionToken) return
    const seq = artifactSeqRef.current + 1
    artifactSeqRef.current = seq
    artifactAbortRef.current?.abort()
    const controller = new AbortController()
    artifactAbortRef.current = controller
    setArtifactSample((prev) => ({ status: 'loading', report: prev.report, error: null }))
    try {
      const report = await sampleVideoArtifacts(connection, targetPath, {
        numSamples: options.numSamples,
        seed: options.seed,
        signal: controller.signal,
      })
      if (seq !== artifactSeqRef.current) return
      setArtifactSample({ status: 'ready', report, error: null })
      if (
        options.autoOpenModal
        && report.detected_types.length > 0
        && autoOpenedForPathRef.current !== targetPath
      ) {
        autoOpenedForPathRef.current = targetPath
        setArtifactPickerOpen(true)
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') return
      if (seq !== artifactSeqRef.current) return
      const message = err instanceof Error ? err.message : 'Could not sample video artifacts.'
      setArtifactSample((prev) => ({ status: 'error', report: prev.report, error: message }))
    }
  }, [connection])

  // Auto-sample blur/mosaic types when a video file is loaded and the core connection is ready.
  useEffect(() => {
    artifactAbortRef.current?.abort()
    artifactSeqRef.current += 1
    setArtifactPickerOpen(false)
    if (!primaryPath) {
      autoOpenedForPathRef.current = null
      setArtifactSample({ status: 'idle', report: null, error: null })
      return
    }
    setArtifactSample({ status: 'idle', report: null, error: null })
    if (!connection.connected || connection.port === null || !connection.sessionToken) return
    const timer = window.setTimeout(() => {
      void runArtifactSample(primaryPath, { autoOpenModal: true })
    }, 250)
    return () => {
      window.clearTimeout(timer)
      artifactAbortRef.current?.abort()
    }
  }, [primaryPath, connection.connected, connection.port, connection.sessionToken, runArtifactSample])

  const abortActiveFrameRequest = useCallback(() => {
    frameAbortRef.current?.abort()
    frameAbortRef.current = null
    const activeId = activePreviewRequestIdRef.current
    activePreviewRequestIdRef.current = null
    if (activeId && connectionRef.current.connected) {
      void cancelPreviewRequest(connectionRef.current, activeId)
    }
  }, [])

  const handleCancelRender = useCallback(() => {
    frameSeqRef.current += 1
    abortActiveFrameRequest()
    setFrame((previous) => ({
      ...previous,
      status: previous.original ? 'ready' : 'idle',
      message: 'Preview render cancelled.',
    }))
  }, [abortActiveFrameRequest])

  const resolvePlayableStream = useCallback(async (
    targetPath: string,
    options?: { loadingMessage?: string; retry?: boolean },
  ) => {
    if (!targetPath || !connection.connected) {
      setMediaStream(EMPTY_MEDIA_STREAM)
      return
    }
    const seq = mediaStreamSeqRef.current + 1
    mediaStreamSeqRef.current = seq
    mediaStreamAbortRef.current?.abort()
    const controller = new AbortController()
    mediaStreamAbortRef.current = controller
    setMediaStream({
      status: 'loading',
      url: null,
      transcoded: false,
      message: options?.loadingMessage ?? 'Preparing instant stream…',
    })

    let retryProxy = options?.retry === true
    let pollIntervalMs = STREAM_POLL_INITIAL_INTERVAL_MS
    for (;;) {
      if (controller.signal.aborted || seq !== mediaStreamSeqRef.current) return
      const result = await requestPlayableMediaStream(connection, targetPath, {
        signal: controller.signal,
        retry: retryProxy,
      })
      retryProxy = false
      if (controller.signal.aborted || seq !== mediaStreamSeqRef.current) return
      if (!result.ok) {
        if (result.code === 'cancelled') return
        setMediaStream({
          status: 'error',
          url: null,
          transcoded: false,
          message: result.message || 'Could not prepare a playable video stream.',
        })
        return
      }
      const stream = result.value
      if (stream.status === 'error') {
        setMediaStream({
          status: 'error',
          url: null,
          transcoded: stream.transcoded,
          mode: stream.mode,
          message: stream.message || 'Failed to prepare a playable video stream.',
        })
        return
      }
      if (stream.status === 'preparing' || stream.mode === 'preparing') {
        setMediaStream({
          status: 'preparing',
          url: null,
          transcoded: stream.transcoded,
          mode: stream.mode ?? 'preparing',
          message: stream.message || 'Preparing instant stream…',
        })
        const keptWaiting = await waitWithAbort(pollIntervalMs, controller.signal)
        if (!keptWaiting) return
        pollIntervalMs = Math.min(STREAM_POLL_MAX_INTERVAL_MS, Math.ceil(pollIntervalMs * 1.6))
        continue
      }
      setMediaStream({
        status: 'ready',
        url: stream.streamUrl,
        transcoded: stream.transcoded,
        mode: stream.mode,
        message: stream.message ?? null,
      })
      return
    }
  }, [connection])

  const handleRetryStream = useCallback(() => {
    if (!primaryPath || !connection.connected) return
    streamRetryCountRef.current = 0
    void resolvePlayableStream(primaryPath, { loadingMessage: 'Requesting a fresh playable stream…', retry: true })
  }, [connection.connected, primaryPath, resolvePlayableStream])

  const handleVideoPlaybackError = useCallback(() => {
    if (!primaryPath) return
    if (connection.connected && streamRetryCountRef.current < MAX_STREAM_RETRIES) {
      streamRetryCountRef.current += 1
      void resolvePlayableStream(primaryPath, {
        loadingMessage: `Retrying playable stream (${streamRetryCountRef.current}/${MAX_STREAM_RETRIES})…`,
        retry: true,
      })
      return
    }
    if (mediaStream.url && nativePlayableContainer && fallbackAssetSource && mediaStream.url !== fallbackAssetSource) {
      setMediaStream({
        status: 'ready',
        url: fallbackAssetSource,
        transcoded: false,
        mode: 'direct',
        message: 'Stream ticket failed — playing direct local file.',
      })
      return
    }
    setMediaStream({
      status: 'error',
      url: null,
      transcoded: mediaStream.transcoded,
      mode: mediaStream.mode,
      message: mediaStream.message || 'Video playback failed in this player. Try Retry Stream.',
    })
  }, [connection.connected, fallbackAssetSource, mediaStream.message, mediaStream.mode, mediaStream.transcoded, mediaStream.url, nativePlayableContainer, primaryPath, resolvePlayableStream])

  // Probe the primary file whenever the core connection or the source path changes.
  useEffect(() => {
    abortActiveFrameRequest()
    frameSeqRef.current += 1
    wantPlayRef.current = false
    setPlaying(false)
    setFrameIndex(0)
    setFrame(EMPTY_FRAME)
    if (!primaryPath) {
      setProbe(IDLE_PROBE)
      return
    }
    if (!connection.connected) {
      setProbe({ status: 'offline', info: null, message: 'Core offline. Showing the native player; frame scrubbing needs the desktop core.' })
      return
    }
    let active = true
    setProbe({ status: 'loading', info: null, message: 'Reading video metadata…' })
    void probeVideoPreview(connection, primaryPath).then((result) => {
      if (!active) return
      if (result.ok) {
        setProbe({ status: 'ready', info: result.value, message: null })
      } else {
        setProbe({ status: 'error', info: null, message: result.message })
      }
    })
    return () => {
      active = false
    }
  }, [connection, primaryPath, abortActiveFrameRequest])

  // Mint a playable HTTP Range stream (with automatic FFmpeg proxy for .mkv/.ts/HEVC) whenever a video is loaded.
  useEffect(() => {
    streamRetryCountRef.current = 0
    if (!primaryPath || !connection.connected) {
      mediaStreamAbortRef.current?.abort()
      mediaStreamSeqRef.current += 1
      setMediaStream(EMPTY_MEDIA_STREAM)
      return
    }
    void resolvePlayableStream(primaryPath)
    return () => {
      mediaStreamAbortRef.current?.abort()
      mediaStreamSeqRef.current += 1
    }
  }, [connection, primaryPath, resolvePlayableStream])

  // Sync playbackRate and mute state to the active video element.
  useEffect(() => {
    const video = videoRef.current
    if (!video) return
    video.playbackRate = playbackRate
    video.muted = muted
  }, [playbackRate, muted, nativeSource, showingVideo])

  // Pausing (or a settings or frame change while paused) requests the frame. Auto-render
  // debounces longer so scrubbing renders only the frame the user settles on.
  const requestFrame = async (
    render: boolean,
    overrides?: {
      switchToSplit?: boolean
      demosaic?: boolean
      deblur?: boolean
      face?: boolean
      upscale?: boolean
      subtitle?: boolean
    },
  ) => {
    if (!primaryPath || !coreReady) return
    if (render && overrides?.switchToSplit) {
      setPlaying(false)
      setViewMode((current) => (current === 'side' || current === 'rendered' ? current : 'split'))
    }
    const seq = frameSeqRef.current + 1
    frameSeqRef.current = seq
    abortActiveFrameRequest()
    const controller = new AbortController()
    frameAbortRef.current = controller
    previewReqCounterRef.current += 1
    const requestId = `preview-${previewReqCounterRef.current}-${Date.now()}`
    activePreviewRequestIdRef.current = requestId
    setFrame((previous) => ({ ...previous, status: 'loading', message: null }))
    const useDemosaic = overrides?.demosaic ?? demosaicParams.enabled
    const useDeblur = overrides?.deblur ?? instantDeblur
    const useFace = overrides?.face ?? effectiveFaceInstant
    const useUpscale = overrides?.upscale ?? upscaleParams.enabled
    const useSubtitle = overrides?.subtitle ?? effectiveSubtitleInstant
    const result = await renderPreviewFrame(
      connection,
      {
        path: primaryPath,
        frameIndex,
        requestId,
        render: render && (useDemosaic || useDeblur || useFace || useUpscale || useSubtitle || convertOnlyVisual),
        demosaic: { ...demosaicParams, enabled: useDemosaic },
        upscale: { ...upscaleParams, enabled: useUpscale },
        ...(useDeblur ? { blurRescue: { enabled: true, backend: safeBlurBackend } } : {}),
        ...(useFace ? { faceEnhancement: { enabled: true, backend: safeFaceBackend } } : {}),
        ...(useSubtitle ? {
          subtitlePreview: {
            enabled: true,
            checkpoint: subtitleWorkflow.checkpoint,
            task: safeSubtitleTask,
          },
        } : {}),
        ...(activeRoiBox ? { roiBox: activeRoiBox } : {}),
        nonCommercialAccepted: restorationSettings.non_commercial_accepted ?? licenseAccepted(),
        strength: restorationSettings.ltx_strength ?? 1.05,
        ...(convertOnlyVisual && !useDemosaic && !useDeblur && !useFace && !useUpscale && !useSubtitle
          ? { convert_settings: convertSettings }
          : {}),
      },
      { signal: controller.signal },
    )
    if (activePreviewRequestIdRef.current === requestId) {
      activePreviewRequestIdRef.current = null
    }
    if (seq !== frameSeqRef.current) return
    if (result.ok) {
      setFrame({
        status: result.value.renderError ? 'error' : 'ready',
        frameIndex: result.value.frameIndex,
        original: result.value.originalDataUrl,
        rendered: result.value.renderedDataUrl,
        renderMs: result.value.renderMs,
        activeModelId: result.value.activeModelId,
        stagesApplied: result.value.stagesApplied ?? [],
        sharpnessDeltaPct: result.value.sharpnessDeltaPct ?? null,
        subtitleText: result.value.subtitleText ?? null,
        subtitleLanguage: result.value.subtitleLanguage ?? null,
        convertEstimate: result.value.convert_estimate ?? null,
        renderedKey: result.value.renderedDataUrl ? renderKey : null,
        message: result.value.renderError ?? null,
      })
      return
    }
    if (result.code === 'cancelled') return
    if (result.code === 'unreachable' && connection.connected) {
      void cancelPreviewRequest(connection, requestId)
    }
    setFrame((previous) => ({ ...previous, status: 'error', message: result.message }))
  }

  useEffect(() => {
    if (!primaryPath || !coreReady || playing) return
    if (viewMode === 'player' && !autoRender) return
    const timer = window.setTimeout(
      () => {
        void requestFrame(autoRender)
      },
      autoRender ? AUTO_RENDER_DEBOUNCE_MS : ORIGINAL_DEBOUNCE_MS,
    )
    return () => window.clearTimeout(timer)
    // requestFrame reads the latest render values; every input it depends on is listed here.
  }, [primaryPath, coreReady, playing, viewMode, autoRender, frameIndex, renderKey, hasVisualStage, connection])

  // Keep native <video> playback synced with `playing` and `frameIndex` without ever unmounting <video>.
  useEffect(() => {
    const video = videoRef.current
    if (!video || !nativeSource) return
    if (playing) {
      if (info && info.fps > 0 && video.readyState >= 1) {
        const targetTime = frameIndex / info.fps
        if (Math.abs(video.currentTime - targetTime) > Math.max(0.15, 2 / info.fps)) {
          try {
            video.currentTime = targetTime
          } catch {
            // Ignore seek before metadata is ready.
          }
        }
      }
      if (video.readyState < 2) {
        wantPlayRef.current = true
        return
      }
      wantPlayRef.current = false
      if (video.paused) {
        void video.play().catch((err) => {
          if (err instanceof DOMException && err.name === 'AbortError') return
          wantPlayRef.current = false
          setPlaying(false)
        })
      }
    } else {
      wantPlayRef.current = false
      if (!video.paused) {
        video.pause()
      }
    }
  }, [playing, nativeSource])

  // Fallback timer stepping only when native <video> source is unavailable.
  useEffect(() => {
    if (!playing || !info || hasNativePlayer) return
    const intervalId = window.setInterval(() => {
      setFrameIndex((previous) => Math.min(previous + 1, maxFrame))
    }, playbackIntervalMs(info.fps))
    return () => window.clearInterval(intervalId)
  }, [playing, info, maxFrame, hasNativePlayer])

  useEffect(() => {
    if (playing && info && !hasNativePlayer && frameIndex >= maxFrame) setPlaying(false)
  }, [playing, info, frameIndex, maxFrame, hasNativePlayer])

  const handleBrowseClick = () => {
    if (desktopShell) {
      onBrowseFiles()
      return
    }
    fileInputRef.current?.click()
  }

  const handleHtmlFiles = (files: File[]) => {
    if (files.length === 0) return
    const paths = files.map((file) => {
      const maybePath = (file as File & { path?: string }).path
      return maybePath && maybePath.trim().length > 0 ? maybePath : file.name
    })
    onAddPaths(paths, 'file')
    if (!desktopShell) {
      setBrowserUrl(URL.createObjectURL(files[0]))
      setDropNotice(`Added ${paths.length} file(s) in browser preview. Use the desktop app for direct local paths and the core-rendered monitor.`)
    } else {
      setDropNotice(`Selected ${paths.length} video file(s).`)
    }
  }

  const handleFileInputChange = (event: ChangeEvent<HTMLInputElement>) => {
    handleHtmlFiles(Array.from(event.currentTarget.files ?? []))
    event.currentTarget.value = ''
  }

  const handleDragOver = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault()
    event.stopPropagation()
    setDragging(true)
  }

  const handleDragLeave = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault()
    event.stopPropagation()
    setDragging(false)
  }

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault()
    event.stopPropagation()
    setDragging(false)
    // In the desktop shell, Tauri's onDragDropEvent supplies the paths.
    if (desktopShell) return
    handleHtmlFiles(Array.from(event.dataTransfer?.files ?? []))
  }

  const handlePasteSubmit = (event: FormEvent) => {
    event.preventDefault()
    const trimmed = pastePath.trim()
    if (!trimmed) return
    const looksLikeFile = trimmed.includes('.') && !/[\\/]$/.test(trimmed)
    onAddPaths([trimmed], looksLikeFile ? 'file' : 'directory')
    setPastePath('')
    setDropNotice(`Added ${extractBaseName(trimmed) || trimmed}.`)
  }

  const stepFrame = useCallback((delta: number) => {
    wantPlayRef.current = false
    setPlaying(false)
    const nextFrame = clampFrame(frameIndex + delta, maxFrame)
    setFrameIndex(nextFrame)
    seekVideoToFrame(nextFrame)
  }, [frameIndex, maxFrame, seekVideoToFrame])

  const togglePlayback = useCallback(() => {
    if (!info && !nativeSource) return
    if (playing) {
      wantPlayRef.current = false
      setPlaying(false)
      return
    }
    if (info && frameIndex >= maxFrame) {
      setFrameIndex(0)
      seekVideoToFrame(0)
    }
    if (viewMode !== 'player') {
      setViewMode('player')
    }
    const video = videoRef.current
    if (video && nativeSource) {
      if (video.readyState < 2) {
        wantPlayRef.current = true
      } else {
        wantPlayRef.current = false
        if (video.paused) {
          void video.play().catch((err) => {
            if (err instanceof DOMException && err.name === 'AbortError') return
            wantPlayRef.current = false
            setPlaying(false)
          })
        }
      }
    }
    setPlaying(true)
  }, [frameIndex, info, maxFrame, nativeSource, playing, seekVideoToFrame, viewMode])

  const toggleFullscreen = useCallback(() => {
    const stage = monitorStageRef.current
    if (!stage || typeof document === 'undefined') return
    if (document.fullscreenElement === stage) {
      void document.exitFullscreen?.().catch(() => undefined)
    } else if (stage.requestFullscreen) {
      void stage.requestFullscreen().catch(() => undefined)
    }
  }, [])

  // Scoped keyboard shortcuts when a clip is loaded.
  useEffect(() => {
    if (!primarySource || typeof window === 'undefined') return
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.metaKey || event.ctrlKey || event.altKey) return
      if (isEditableEventTarget(event.target)) return
      if (event.key === ' ' || event.code === 'Space') {
        event.preventDefault()
        togglePlayback()
        return
      }
      if (event.key === 'ArrowLeft') {
        if (!info) return
        event.preventDefault()
        const delta = event.shiftKey ? -Math.max(1, Math.round(info.fps * 5)) : -1
        stepFrame(delta)
        return
      }
      if (event.key === 'ArrowRight') {
        if (!info) return
        event.preventDefault()
        const delta = event.shiftKey ? Math.max(1, Math.round(info.fps * 5)) : 1
        stepFrame(delta)
      }
    }
    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [info, primarySource, stepFrame, togglePlayback])

  const handleResetDefaults = () => {
    onModeChange('restore_only')
    onRestorationSettingsChange({ ...DEFAULT_RESTORATION_SETTINGS_V2 })
    onUpscaleSettingsChange(createDefaultUpscaleSettings())
    onSubtitleWorkflowChange(createDefaultSubtitleWorkflowSettings())
    onOutputSettingsChange(createDefaultOutputSettings())
    onConvertToggle?.(false)
    handleConvertSettingsChange(createDefaultConvertSettings())
    setInstantDeblur(false)
    setInstantFaceOverride(null)
    setInstantSubtitleOverride(null)
    setAutoRender(false)
    setZoom(100)
    setPan({ x: 0, y: 0 })
  }

  const handlePanPointerDown = useCallback((event: ReactPointerEvent<HTMLElement>) => {
    if (zoom <= 100 || pickBlurMode || event.button !== 0) return
    panDragRef.current = {
      pointerId: event.pointerId,
      startClientX: event.clientX,
      startClientY: event.clientY,
      startPanX: pan.x,
      startPanY: pan.y,
    }
    didPanMoveRef.current = false
    setIsPanning(true)
    event.currentTarget.setPointerCapture?.(event.pointerId)
  }, [pan.x, pan.y, pickBlurMode, zoom])

  const handlePanPointerMove = useCallback((event: ReactPointerEvent<HTMLElement>) => {
    const drag = panDragRef.current
    if (!drag || drag.pointerId !== event.pointerId) return
    const dx = event.clientX - drag.startClientX
    const dy = event.clientY - drag.startClientY
    if (Math.abs(dx) > 3 || Math.abs(dy) > 3) {
      didPanMoveRef.current = true
    }
    const boundsW = mediaBoxSize?.width ?? monitorStageRef.current?.clientWidth ?? 0
    const boundsH = mediaBoxSize?.height ?? monitorStageRef.current?.clientHeight ?? 0
    setPan(clampPanOffset(drag.startPanX + dx, drag.startPanY + dy, zoom, boundsW, boundsH))
  }, [mediaBoxSize, zoom])

  const finishPanDrag = useCallback((event?: ReactPointerEvent<HTMLElement>) => {
    const drag = panDragRef.current
    if (!drag) return
    if (event && drag.pointerId !== event.pointerId) return
    panDragRef.current = null
    setIsPanning(false)
  }, [])

  const handleStageToggle = (stage: StudioStageId) => {
    const nextToggles = {
      demosaic: stage === 'demosaic' ? !stages.demosaic : stages.demosaic,
      upscale: stage === 'upscale' ? !stages.upscale : stages.upscale,
      subtitles: stage === 'subtitles' ? !stages.subtitles : stages.subtitles,
      convert: convertActive,
    }
    const next = resolveModeFromToggles(nextToggles) ?? toggleStageInMode(mode, stage)
    if (next) onModeChange(next)
  }

  const handleConvertToggle = (enabled: boolean) => {
    onConvertToggle?.(enabled)
    const next = resolveModeFromToggles({
      demosaic: stages.demosaic,
      upscale: stages.upscale,
      subtitles: stages.subtitles,
      convert: enabled,
    })
    if (next && next !== mode) {
      onModeChange(next)
    } else if (!enabled && (mode === 'convert_only' || mode === 'convert_and_subtitle')) {
      onModeChange(stages.subtitles ? 'subtitle_only' : 'upscale_only')
    }
  }

  const handleSaveProfile = (event: FormEvent) => {
    event.preventDefault()
    const name = saveName.trim()
    if (!name) {
      setSaveError('Name the profile first.')
      return
    }
    const profile = buildProfileFromDraft({
      id: createStudioProfileId(),
      name,
      createdAt: new Date().toISOString(),
      draft: {
        mode,
        upscaleSettings,
        restorationSettings,
        subtitleWorkflow,
        outputSettings,
        ...(convertActive ? { convertSettings } : {}),
      },
    })
    const result = saveCustomProfile(profile)
    setCustomProfiles(result.profiles)
    if (result.ok) {
      setSaveOpen(false)
      setSaveName('')
      setSaveError(null)
    } else {
      setSaveError(result.error)
    }
  }

  const handleDeleteProfile = (id: string) => {
    setCustomProfiles(deleteCustomProfile(id).profiles)
  }

  const applyWipePosition = useCallback((percent: number) => {
    wipeOverlayRef.current?.style.setProperty('clip-path', `inset(0 ${100 - percent}% 0 0)`)
    wipeHandleRef.current?.style.setProperty('left', `${percent}%`)
  }, [])

  const handleWipePointer = useCallback((event: ReactPointerEvent<HTMLDivElement>, phase: 'down' | 'move') => {
    if (phase === 'down') {
      wipeDraggingRef.current = true
      event.currentTarget.setPointerCapture(event.pointerId)
    } else if (!wipeDraggingRef.current) {
      return
    }
    const rect = event.currentTarget.getBoundingClientRect()
    if (rect.width <= 0) return
    const nextPercent = clampSplitPercent(((event.clientX - rect.left) / rect.width) * 100)
    wipePercentRef.current = nextPercent
    applyWipePosition(nextPercent)
  }, [applyWipePosition])

  const finishWipeDrag = useCallback(() => {
    if (!wipeDraggingRef.current) return
    wipeDraggingRef.current = false
    setSplitPercent(wipePercentRef.current)
  }, [])

  const profiles = useMemo<StudioProfile[]>(
    () => [...BUILTIN_STUDIO_PROFILES, ...BUILTIN_CONVERT_PROFILES, ...customProfiles],
    [customProfiles],
  )
  const restorationExt = restorationSettings as RestorationSettingsSubset & { non_commercial_accepted?: boolean }
  const activePerformanceMode: PerformanceMode = performanceModeProp ?? localPerformanceMode
  const isLtxSelected = activePerformanceMode !== 'turbo_trt' && restorationSettings.model_id === 'kiyo-ltx-v1.2'
  const ltxAcknowledged = restorationExt.non_commercial_accepted ?? ltxAckLocal
  const restorationSpecialistsValue: RestorationSpecialistsValue = {
    performance_mode: activePerformanceMode,
    restore_general_enabled: restorationSettings.restore_general_enabled ?? true,
    face_enhancement_enabled: restorationSettings.face_enhancement_enabled ?? false,
    face_backend: restorationSettings.face_backend ?? 'gfpgan',
    face_identity_lock_enabled: restorationSettings.face_identity_lock_enabled ?? false,
    allow_non_commercial_identity_models: restorationSettings.allow_non_commercial_identity_models ?? false,
    identity_anchor_mode: restorationSettings.reference_face_path ? 'custom_reference' : identityAnchorMode,
    reference_face_path: restorationSettings.reference_face_path ?? null,
    reference_face_preview_url: referenceFacePreviewUrl
      ?? (desktopShell && restorationSettings.reference_face_path ? convertFileSrc(restorationSettings.reference_face_path) : null),
    blur_backend: restorationSettings.blur_backend ?? 'auto',
    prior_demosaic_sensitivity: restorationSettings.prior_demosaic_sensitivity ?? 'normal',
  }
  const restorationBlockers = stages.demosaic
    ? getRestorationBlockers(restorationSpecialistsValue, ltxAcknowledged)
    : []
  const effectiveSubmitBlocker = submitBlocker ?? restorationBlockers[0]?.message ?? null
  const effectiveCanSubmit = canSubmit && restorationBlockers.length === 0
  const startDisabled = !effectiveCanSubmit || sources.length !== 1 || primarySource === null
  const hint = effectiveSubmitBlocker
    ?? (sources.length === 0
      ? 'Add a video to begin.'
      : effectiveCanSubmit
        ? `${pipelineLabel} ready.`
        : 'Settings need attention before processing.')

  const handleRestorationSpecialistsChange = (next: RestorationSpecialistsValue) => {
    setIdentityAnchorMode(next.identity_anchor_mode)
    onIdentityAnchorModeChange?.(next.identity_anchor_mode)
    if (next.performance_mode !== activePerformanceMode) {
      if (onPerformanceModeChange) {
        onPerformanceModeChange(next.performance_mode)
      } else {
        setLocalPerformanceMode(next.performance_mode)
      }
    }
    const nextModelId = next.performance_mode === 'cinema'
      ? 'kiyo-ltx-v1.2'
      : restorationSettings.model_id === 'kiyo-ltx-v1.2'
        ? 'kiyo-v4'
        : restorationSettings.model_id
    onRestorationSettingsChange({
      ...restorationSettings,
      model_id: nextModelId,
      restore_general_enabled: next.restore_general_enabled,
      face_enhancement_enabled: next.face_enhancement_enabled,
      face_backend: next.face_backend,
      face_identity_lock_enabled: next.face_identity_lock_enabled,
      allow_non_commercial_identity_models: next.allow_non_commercial_identity_models,
      reference_face_path: next.identity_anchor_mode === 'custom_reference' ? next.reference_face_path : null,
      ...(next.blur_backend === undefined ? {} : { blur_backend: next.blur_backend }),
      ...(next.prior_demosaic_sensitivity === undefined
        ? {}
        : { prior_demosaic_sensitivity: next.prior_demosaic_sensitivity }),
    })
  }

  const handleReferenceFaceFileInput = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.currentTarget.files?.[0]
    event.currentTarget.value = ''
    if (!file) return
    const nativePath = getNativeReferenceFacePath(file)
    if (!nativePath) {
      setDropNotice('Reference photo selection requires a native absolute path from the Nirmal desktop shell.')
      setReferenceFacePreviewUrl(null)
      setIdentityAnchorMode('auto_closeups')
      onIdentityAnchorModeChange?.('auto_closeups')
      onRestorationSettingsChange({ ...restorationSettings, reference_face_path: null })
      return
    }
    setDropNotice(null)
    setReferenceFacePreviewUrl(URL.createObjectURL(file))
    setIdentityAnchorMode('custom_reference')
    onIdentityAnchorModeChange?.('custom_reference')
    onRestorationSettingsChange({
      ...restorationSettings,
      reference_face_path: nativePath,
    })
  }

  const triggerPickReferenceFace = () => {
    if (onPickReferenceFace) {
      onPickReferenceFace()
      return
    }
    refFaceInputRef.current?.click()
  }

  const clearReferenceFace = () => {
    setReferenceFacePreviewUrl(null)
    onRestorationSettingsChange({
      ...restorationSettings,
      reference_face_path: null,
    })
  }

  const applyPickedArtifactSelection = useCallback((picked: {
    artifactType: string
    label: string
    confidence: number | null
    box: [number, number, number, number] | null
    frameWidth: number
    frameHeight: number
    frameIndex: number
  }) => {
    const nextSelected = selectIdentifiedArtifactType(
      restorationSettings.selected_artifact_types,
      picked.artifactType,
    )
    onRestorationSettingsChange({
      ...restorationSettings,
      selected_artifact_types: nextSelected,
    })
    setPickedHighlight(picked)
    setPickToast({
      kind: 'matched',
      message: `Selected ${picked.label} — will be detected and removed across ALL frames of this video`,
      canOpenPicker: true,
    })
  }, [onRestorationSettingsChange, restorationSettings])

  const handlePickSampleBox = useCallback((
    overlay: FrameSampleBoxOverlay,
    event: ReactMouseEvent<HTMLButtonElement>,
  ) => {
    event.stopPropagation()
    if (videoRef.current && !videoRef.current.paused) {
      videoRef.current.pause()
    }
    setPlaying(false)
    applyPickedArtifactSelection({
      artifactType: overlay.artifactType,
      label: overlay.label,
      confidence: overlay.confidence,
      box: overlay.box,
      frameWidth: overlay.frameWidth,
      frameHeight: overlay.frameHeight,
      frameIndex: overlay.frameIndex,
    })
  }, [applyPickedArtifactSelection])

  const mediaNaturalWidth = info?.width
    ?? (nativeMeta && nativeMeta.path === primaryPath ? nativeMeta.width : 0)
    ?? artifactSample.report?.width
    ?? 0
  const mediaNaturalHeight = info?.height
    ?? (nativeMeta && nativeMeta.path === primaryPath ? nativeMeta.height : 0)
    ?? artifactSample.report?.height
    ?? 0

  const handleMonitorPickClick = useCallback(async (event: ReactMouseEvent<HTMLDivElement>) => {
    if (!pickBlurMode || !primaryPath) return
    event.stopPropagation()

    let activeFrameIndex = frameIndex
    const video = videoRef.current
    if (video) {
      if (!video.paused) video.pause()
      if (info && info.fps > 0 && Number.isFinite(video.currentTime)) {
        activeFrameIndex = clampFrame(Math.round(video.currentTime * info.fps), maxFrame)
        setFrameIndex(activeFrameIndex)
      }
    }
    if (playing) setPlaying(false)

    if (!connection.connected || connection.port === null || !connection.sessionToken) {
      setPickToast({
        kind: 'miss',
        message: 'Connect to the Nirmal desktop core to identify blur or mosaic on this frame.',
        canOpenPicker: false,
      })
      return
    }

    const rect = event.currentTarget.getBoundingClientRect()
    const point = computeNormalizedMediaPoint(
      event.clientX,
      event.clientY,
      rect,
      mediaNaturalWidth,
      mediaNaturalHeight,
    )
    if (!point) return

    const seq = pickSeqRef.current + 1
    pickSeqRef.current = seq
    pickAbortRef.current?.abort()
    const controller = new AbortController()
    pickAbortRef.current = controller
    setPickLoading(true)

    try {
      const result = await identifyArtifactAtPoint(connection, {
        path: primaryPath,
        frameIndex: activeFrameIndex,
        xNorm: point.xNorm,
        yNorm: point.yNorm,
        signal: controller.signal,
      })
      if (seq !== pickSeqRef.current) return
      setPickLoading(false)
      if (result.matched && result.artifact_type) {
        const displayLabel = result.label ?? result.artifact_type
        applyPickedArtifactSelection({
          artifactType: result.artifact_type,
          label: displayLabel,
          confidence: result.confidence,
          box: result.box,
          frameWidth: result.frame_width || mediaNaturalWidth,
          frameHeight: result.frame_height || mediaNaturalHeight,
          frameIndex: result.frame_index,
        })
      } else {
        setPickedHighlight(null)
        const targetW = result.frame_width || mediaNaturalWidth
        const targetH = result.frame_height || mediaNaturalHeight
        setPickToast({
          kind: 'miss',
          message: result.message || 'No mosaic or blur auto-detected at that spot — you can still target the clicked smudged area directly.',
          canOpenPicker: false,
          manualTarget: targetW > 0 && targetH > 0
            ? {
                xNorm: point.xNorm,
                yNorm: point.yNorm,
                frameWidth: targetW,
                frameHeight: targetH,
                frameIndex: activeFrameIndex,
              }
            : undefined,
        })
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') return
      if (seq !== pickSeqRef.current) return
      setPickLoading(false)
      setPickedHighlight(null)
      setPickToast({
        kind: 'error',
        message: err instanceof Error ? err.message : 'Could not identify blur at that spot.',
        canOpenPicker: false,
      })
    }
  }, [
    applyPickedArtifactSelection,
    connection,
    frameIndex,
    info,
    maxFrame,
    mediaNaturalHeight,
    mediaNaturalWidth,
    pickBlurMode,
    playing,
    primaryPath,
  ])

  const sampleBoxesForCurrentFrame = useMemo(
    () => getSampleBoxesForFrame(artifactSample.report, frameIndex),
    [artifactSample.report, frameIndex],
  )
  const containedOverlayStyle = useMemo(() => {
    if (!mediaBoxSize || mediaNaturalWidth <= 0 || mediaNaturalHeight <= 0) {
      return { left: 0, top: 0, width: '100%', height: '100%' }
    }
    const contained = computeContainedMediaRect(
      mediaBoxSize.width,
      mediaBoxSize.height,
      mediaNaturalWidth,
      mediaNaturalHeight,
    )
    return {
      left: `${contained.left}px`,
      top: `${contained.top}px`,
      width: `${contained.width}px`,
      height: `${contained.height}px`,
    }
  }, [mediaBoxSize, mediaNaturalHeight, mediaNaturalWidth])

  const renderArtifactOverlayLayer = () => {
    const showSampleOutlines = pickBlurMode && sampleBoxesForCurrentFrame.length > 0
    const highlightBoxPct = activeHighlight?.box
      ? computeBoxPercentRect(activeHighlight.box, activeHighlight.frameWidth, activeHighlight.frameHeight)
      : null
    if (!pickBlurMode && !highlightBoxPct) return null
    return (
      <div
        role={pickBlurMode ? 'button' : undefined}
        tabIndex={pickBlurMode ? 0 : undefined}
        aria-label={pickBlurMode ? 'Click on a mosaic or blurred area to identify it' : undefined}
        onClick={pickBlurMode ? (event) => void handleMonitorPickClick(event) : undefined}
        style={{
          position: 'absolute',
          ...containedOverlayStyle,
          zIndex: 5,
          pointerEvents: pickBlurMode ? 'auto' : 'none',
          cursor: pickBlurMode ? (pickLoading ? 'wait' : 'crosshair') : 'default',
        }}
      >
        {showSampleOutlines && sampleBoxesForCurrentFrame.map((overlay, idx) => {
          const pct = computeBoxPercentRect(overlay.box, overlay.frameWidth, overlay.frameHeight)
          if (!pct) return null
          return (
            <button
              key={`${overlay.artifactType}-${overlay.frameIndex}-${idx}`}
              type="button"
              onClick={(event) => handlePickSampleBox(overlay, event)}
              title={`Select ${overlay.label} (${Math.round(overlay.confidence * 100)}%)`}
              aria-label={`Select detected ${overlay.label}`}
              style={{
                position: 'absolute',
                left: `${pct.leftPct}%`,
                top: `${pct.topPct}%`,
                width: `${pct.widthPct}%`,
                height: `${pct.heightPct}%`,
                padding: 0,
                border: '1.5px dashed rgba(34, 211, 238, 0.92)',
                borderRadius: '4px',
                background: 'rgba(34, 211, 238, 0.1)',
                cursor: 'pointer',
              }}
            >
              <span
                style={{
                  position: 'absolute',
                  left: 0,
                  top: '-22px',
                  padding: '1px 6px',
                  borderRadius: '4px',
                  background: 'rgba(8, 18, 28, 0.88)',
                  border: '1px solid rgba(34, 211, 238, 0.7)',
                  color: '#67e8f9',
                  fontSize: '0.6875rem',
                  fontWeight: 600,
                  whiteSpace: 'nowrap',
                  pointerEvents: 'none',
                }}
              >
                {formatIdentifiedArtifactLabel(overlay.label, overlay.artifactType, overlay.confidence)}
              </span>
            </button>
          )
        })}

        {highlightBoxPct && activeHighlight && (
          <div
            data-testid="picked-artifact-highlight"
            style={{
              position: 'absolute',
              left: `${highlightBoxPct.leftPct}%`,
              top: `${highlightBoxPct.topPct}%`,
              width: `${highlightBoxPct.widthPct}%`,
              height: `${highlightBoxPct.heightPct}%`,
              border: '2px solid #22d3ee',
              borderRadius: '4px',
              background: 'rgba(16, 185, 129, 0.16)',
              boxShadow: '0 0 0 2px rgba(16, 185, 129, 0.35), 0 0 18px rgba(34, 211, 238, 0.65), inset 0 0 10px rgba(16, 185, 129, 0.22)',
              pointerEvents: 'none',
            }}
          >
            <span
              style={{
                position: 'absolute',
                left: 0,
                top: '-24px',
                padding: '2px 8px',
                borderRadius: '4px',
                background: 'rgba(6, 22, 28, 0.94)',
                border: '1px solid #34d399',
                color: '#6ee7b7',
                fontSize: '0.75rem',
                fontWeight: 600,
                whiteSpace: 'nowrap',
                boxShadow: '0 2px 10px rgba(0, 0, 0, 0.45)',
              }}
            >
              {formatIdentifiedArtifactLabel(
                activeHighlight.label,
                activeHighlight.artifactType,
                activeHighlight.confidence,
              )}
            </span>
          </div>
        )}
      </div>
    )
  }

  const resolutionText = info
    ? `${info.width}×${info.height}`
    : nativeMeta && nativeMeta.path === primaryPath
      ? `${nativeMeta.width}×${nativeMeta.height}`
      : '—'
  const modelText = frame.rendered
    ? (frame.activeModelId ?? 'GPU render')
    : hasVisualStage
      ? 'Original only'
      : 'No GPU stage'
  const timelineNote = timelineStatus({ probe, frame, hasVisualStage, renderedStale, autoRender, frameIndex, playing })
  const renderDisabled = !coreReady || !hasVisualStage
  const subtitleExt = subtitleWorkflow as SubtitleWorkflowSettings & { vad_filter?: boolean; sidecar_srt?: boolean }
  const vadFilterEnabled = subtitleExt.vad_filter ?? false
  const saveSrtSidecar = subtitleExt.sidecar_srt ?? false
  const outputExt = outputSettings as OutputSettings & { encoder_preference?: OutputEncoderPreference }
  const outputEncoder: OutputEncoderPreference = OUTPUT_ENCODER_VALUES.includes(
    outputExt.encoder_preference as OutputEncoderPreference,
  )
    ? (outputExt.encoder_preference as OutputEncoderPreference)
    : 'auto'
  const spliceMode: SpliceMode = outputSettings.splice_mode && SPLICE_MODES.includes(outputSettings.splice_mode)
    ? outputSettings.splice_mode
    : 'auto'
  const spliceModeNote = getSpliceModeNote(mode, scaleFactor)

  const restorationModelOptions = useMemo(
    () => withInstalledBadge(RESTORATION_MODEL_OPTIONS, readyRestorationModels),
    [readyRestorationModels],
  )
  const upscaleModelOptions = useMemo(
    () => withInstalledBadge(UPSCALE_MODEL_OPTIONS, readyUpscaleModels),
    [readyUpscaleModels],
  )
  const restorationOption = ensureOption(restorationModelOptions, restorationSettings.model_id)
  const upscaleModelOption = ensureOption(upscaleModelOptions, upscaleSettings.model_id)
  const whisperModelOption = ensureOption(WHISPER_MODEL_OPTIONS, subtitleWorkflow.checkpoint)
  const zoomPanTransform = zoom > 100
    ? `translate(${pan.x}px, ${pan.y}px) scale(${zoom / 100})`
    : 'none'
  const panCursor = zoom > 100 && !pickBlurMode ? (isPanning ? 'grabbing' : 'grab') : undefined

  // Shown in both states so a folder-only selection can still be listed and removed.
  const sourceStrip = sources.length === 0 ? null : (
    <ul className="pro-source-strip" aria-label="Loaded sources">
      {sources.map((item) => {
        const name = extractBaseName(item.path) || item.path
        const ext = item.kind === 'directory' ? 'DIR' : extractVideoExtension(item.path)
        return (
          <li key={item.id} className="pro-source-chip" title={item.path}>
            <span className="pro-source-ext">{ext}</span>
            <strong>{name}</strong>
            <button type="button" className="pro-chip-remove" onClick={() => onRemoveSource(item.id)} aria-label={`Remove ${name}`}>
              <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" aria-hidden="true" focusable="false">
                <path d="m7 7 10 10M17 7 7 17" />
              </svg>
            </button>
          </li>
        )
      })}
      {sources.length > 1 && (
        <li>
          <button type="button" className="pro-link-btn" onClick={onClearSources}>Clear all</button>
        </li>
      )}
    </ul>
  )

  const megapixelsText = useMemo(() => {
    const w = info?.width ?? (nativeMeta && nativeMeta.path === primaryPath ? nativeMeta.width : 0)
    const h = info?.height ?? (nativeMeta && nativeMeta.path === primaryPath ? nativeMeta.height : 0)
    if (w > 0 && h > 0) return `${((w * h) / 1_000_000).toFixed(2)} MP`
    return '—'
  }, [info?.height, info?.width, nativeMeta, primaryPath])

  const fftCurvePath = useMemo(() => {
    const boost = frame.sharpnessDeltaPct !== null ? Math.max(-20, Math.min(80, frame.sharpnessDeltaPct)) / 100 : 0.28
    const yMid = Math.max(12, Math.min(60, 44 - boost * 32))
    const yPeak = Math.max(8, Math.min(54, 30 - boost * 28))
    const yTail = Math.max(16, Math.min(64, 52 - boost * 24))
    return `M 4 64 C 28 58, 52 ${yMid}, 86 ${yPeak} S 148 ${yMid + 4}, 196 ${yTail}`
  }, [frame.sharpnessDeltaPct])

  const renderGpuOrbitCard = (label: string, sublabel: string) => (
    <div
      className="pro-aux-orbit-card"
      style={{
        display: 'flex',
        alignItems: 'center',
        gap: '10px',
        padding: '10px',
        border: '1px solid var(--nrm-border)',
        borderRadius: 'var(--nrm-radius-sm, 6px)',
        background: 'var(--nrm-bg-raised)',
      }}
    >
      <div className={`nrm-orbit-3d${connection.connected ? '' : ' paused'}`} aria-hidden="true">
        <span className="nrm-orbit-ring" />
        <span className="nrm-orbit-ring nrm-orbit-ring-b" />
        <span className="nrm-orbit-ring nrm-orbit-ring-c" />
        <span className="nrm-orbit-core" />
      </div>
      <div style={{ display: 'grid', gap: '2px', minWidth: 0 }}>
        <strong style={{ fontSize: '0.72rem', letterSpacing: '0.06em', textTransform: 'uppercase' }}>{label}</strong>
        <span style={{ fontSize: '0.7rem', color: 'var(--nrm-text-muted)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
          {sublabel}
        </span>
      </div>
    </div>
  )

  return (
    <div
      className="pro-studio-workspace"
      data-layout={activeLayout}
      data-drawer-open={oledDrawerOpen ? 'true' : 'false'}
      data-active-scan-job-id={activeScanJobId ?? undefined}
      data-legacy-render-label="⚡ Render Frame"
    >
      <aside className="pro-aux-panel" aria-label="Workspace auxiliary panel" data-aux-layout={activeLayout}>
        {activeLayout === 'swiss-hardware' && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '10px', height: '100%', minHeight: 0 }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '8px' }}>
              <strong style={{ fontSize: '0.72rem', letterSpacing: '0.1em', fontFamily: 'var(--nrm-font-mono)' }}>INPUT RACK</strong>
              <span className="pro-hud-pill">{sources.length}</span>
            </div>
            <button type="button" className="pro-btn-tonal" onClick={handleBrowseClick} style={{ width: '100%', justifyContent: 'center' }}>
              + Add Clip
            </button>
            <ul style={{ listStyle: 'none', margin: 0, padding: 0, display: 'grid', gap: '6px', overflowY: 'auto', flex: '1 1 0', alignContent: 'start' }}>
              {sources.length === 0 ? (
                <li style={{ fontSize: '0.74rem', color: 'var(--nrm-text-muted)', padding: '8px', border: '1px dashed var(--nrm-border)', borderRadius: 'var(--nrm-radius-sm, 4px)' }}>
                  No clips mounted.
                </li>
              ) : (
                sources.map((item, idx) => {
                  const name = extractBaseName(item.path) || item.path
                  const ext = item.kind === 'directory' ? 'DIR' : extractVideoExtension(item.path)
                  const isPrimary = item.id === primarySource?.id
                  return (
                    <li
                      key={item.id}
                      title={item.path}
                      style={{
                        display: 'grid',
                        gap: '3px',
                        padding: '7px 8px',
                        border: isPrimary ? '1px solid var(--nrm-accent)' : '1px solid var(--nrm-border)',
                        borderRadius: 'var(--nrm-radius-sm, 4px)',
                        background: 'var(--nrm-bg-raised)',
                      }}
                    >
                      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '6px', minWidth: 0 }}>
                        <span style={{ fontSize: '0.68rem', fontFamily: 'var(--nrm-font-mono)', color: 'var(--nrm-accent)' }}>
                          {String(idx + 1).padStart(2, '0')} · {ext}
                        </span>
                        <strong style={{ fontSize: '0.74rem', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', flex: 1 }}>
                          {name}
                        </strong>
                      </div>
                      <span style={{ fontSize: '0.68rem', color: 'var(--nrm-text-muted)', fontFamily: 'var(--nrm-font-mono)' }}>
                        {isPrimary ? `${resolutionText} · ${info?.codec ?? '—'}` : (item.kind === 'directory' ? 'Batch folder' : 'Queued clip')}
                      </span>
                    </li>
                  )
                })
              )}
            </ul>
            {renderGpuOrbitCard(
              'GPU ORBIT',
              connection.connected
                ? `${frame.activeModelId ?? 'CORE ONLINE'} · ${frame.renderMs !== null ? `${Math.round(frame.renderMs)} ms` : 'READY'}`
                : 'CORE OFFLINE',
            )}
          </div>
        )}

        {activeLayout === 'batch-filmstrip' && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '10px', height: '100%', minHeight: 0 }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '8px' }}>
              <strong style={{ fontSize: '0.72rem', letterSpacing: '0.09em', fontFamily: 'var(--nrm-font-mono)' }}>CLIP FILMSTRIP</strong>
              <span className="pro-hud-pill">{sources.length}</span>
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '6px' }}>
              <button type="button" className="pro-btn-tonal" onClick={handleBrowseClick} style={{ fontSize: '0.72rem', padding: '0 8px' }}>
                + Add Clip
              </button>
              <button type="button" className="pro-btn-ghost" onClick={onBrowseFolder} style={{ fontSize: '0.72rem', padding: '0 8px' }}>
                + Add Folder
              </button>
            </div>
            <ul style={{ listStyle: 'none', margin: 0, padding: 0, display: 'grid', gap: '6px', overflowY: 'auto', flex: '1 1 0', alignContent: 'start' }}>
              {sources.length === 0 ? (
                <li style={{ fontSize: '0.74rem', color: 'var(--nrm-text-muted)', padding: '10px 8px', border: '1px dashed var(--nrm-border)', borderRadius: 'var(--nrm-radius-sm, 6px)' }}>
                  Add clips or folders to build a batch filmstrip.
                </li>
              ) : (
                sources.map((item, idx) => {
                  const name = extractBaseName(item.path) || item.path
                  const ext = item.kind === 'directory' ? 'DIR' : extractVideoExtension(item.path)
                  const isPrimary = item.id === primarySource?.id
                  return (
                    <li
                      key={item.id}
                      title={item.path}
                      style={{
                        display: 'grid',
                        gap: '5px',
                        padding: '7px 8px',
                        border: isPrimary ? '1px solid var(--nrm-accent)' : '1px solid var(--nrm-border)',
                        borderRadius: 'var(--nrm-radius-sm, 6px)',
                        background: 'var(--nrm-bg-raised)',
                      }}
                    >
                      <div style={{ display: 'flex', alignItems: 'center', gap: '6px', minWidth: 0 }}>
                        <span style={{ fontSize: '0.68rem', fontFamily: 'var(--nrm-font-mono)', color: 'var(--nrm-text-muted)' }}>
                          {String(idx + 1).padStart(2, '0')}
                        </span>
                        <span className="pro-source-ext">{ext}</span>
                        <strong style={{ fontSize: '0.74rem', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', flex: 1 }}>
                          {name}
                        </strong>
                        <button
                          type="button"
                          className="pro-chip-remove"
                          onClick={() => onRemoveSource(item.id)}
                          aria-label={`Remove filmstrip item ${name}`}
                        >
                          <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" aria-hidden="true" focusable="false">
                            <path d="m7 7 10 10M17 7 7 17" />
                          </svg>
                        </button>
                      </div>
                      <div
                        className="pro-aux-mini-span"
                        aria-hidden="true"
                        style={{
                          height: '4px',
                          borderRadius: '999px',
                          background: 'var(--nrm-bg-matte, #070a0f)',
                          overflow: 'hidden',
                          display: 'flex',
                          gap: '2px',
                        }}
                      >
                        <span style={{ width: isPrimary ? '62%' : '35%', background: 'var(--nrm-accent)', borderRadius: '999px' }} />
                        <span style={{ width: isPrimary ? '22%' : '18%', background: 'var(--nrm-success)', borderRadius: '999px' }} />
                      </div>
                    </li>
                  )
                })
              )}
            </ul>
            {sources.length > 1 && (
              <button type="button" className="pro-link-btn" onClick={onClearSources} style={{ alignSelf: 'flex-start', fontSize: '0.72rem' }}>
                Clear filmstrip
              </button>
            )}
          </div>
        )}

        {activeLayout === 'optics-hud' && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '10px', height: '100%', minHeight: 0 }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '8px' }}>
              <strong style={{ fontSize: '0.72rem', letterSpacing: '0.1em', fontFamily: 'var(--nrm-font-mono)', color: 'var(--nrm-accent)' }}>
                OPTICS SCOPE
              </strong>
              <span className="pro-hud-pill">Rec.709</span>
            </div>
            <div
              style={{
                padding: '8px',
                border: '1px solid var(--nrm-border)',
                borderRadius: 'var(--nrm-radius-sm, 6px)',
                background: 'var(--nrm-bg-matte, #030507)',
                display: 'grid',
                gap: '6px',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', fontSize: '0.68rem', fontFamily: 'var(--nrm-font-mono)' }}>
                <span style={{ color: 'var(--nrm-text-muted)' }}>FFT SHARPNESS</span>
                <strong style={{ color: 'var(--nrm-accent)' }}>
                  {frame.sharpnessDeltaPct !== null
                    ? (frame.sharpnessDeltaPct >= 0 ? `+${frame.sharpnessDeltaPct}%` : `${frame.sharpnessDeltaPct}%`)
                    : '—'}
                </strong>
              </div>
              <svg viewBox="0 0 200 72" width="100%" height="72" aria-label="FFT sharpness curve" role="img">
                <line x1="0" y1="18" x2="200" y2="18" stroke="rgba(255,255,255,0.08)" strokeDasharray="3 3" />
                <line x1="0" y1="36" x2="200" y2="36" stroke="rgba(255,255,255,0.08)" strokeDasharray="3 3" />
                <line x1="0" y1="54" x2="200" y2="54" stroke="rgba(255,255,255,0.08)" strokeDasharray="3 3" />
                <path
                  d="M 4 64 C 36 60, 62 52, 96 46 S 154 50, 196 58"
                  fill="none"
                  stroke="rgba(148, 163, 184, 0.45)"
                  strokeWidth="1.5"
                />
                <path
                  d={fftCurvePath}
                  fill="none"
                  stroke="var(--nrm-accent, #00E5A0)"
                  strokeWidth="2"
                  strokeLinecap="round"
                />
              </svg>
            </div>
            <dl
              style={{
                display: 'grid',
                gridTemplateColumns: '1fr 1fr',
                gap: '6px',
                margin: 0,
                fontSize: '0.7rem',
                fontFamily: 'var(--nrm-font-mono)',
              }}
            >
              <div style={{ padding: '6px 8px', border: '1px solid var(--nrm-border)', borderRadius: '4px', background: 'var(--nrm-bg-raised)' }}>
                <dt style={{ color: 'var(--nrm-text-muted)', fontSize: '0.62rem' }}>RESOLUTION</dt>
                <dd style={{ margin: '2px 0 0', fontWeight: 600 }}>{resolutionText}</dd>
              </div>
              <div style={{ padding: '6px 8px', border: '1px solid var(--nrm-border)', borderRadius: '4px', background: 'var(--nrm-bg-raised)' }}>
                <dt style={{ color: 'var(--nrm-text-muted)', fontSize: '0.62rem' }}>CODEC</dt>
                <dd style={{ margin: '2px 0 0', fontWeight: 600 }}>{info?.codec ?? '—'}</dd>
              </div>
              <div style={{ padding: '6px 8px', border: '1px solid var(--nrm-border)', borderRadius: '4px', background: 'var(--nrm-bg-raised)' }}>
                <dt style={{ color: 'var(--nrm-text-muted)', fontSize: '0.62rem' }}>FRAME RATE</dt>
                <dd style={{ margin: '2px 0 0', fontWeight: 600 }}>{info ? formatFps(info.fps) : '—'}</dd>
              </div>
              <div style={{ padding: '6px 8px', border: '1px solid var(--nrm-border)', borderRadius: '4px', background: 'var(--nrm-bg-raised)' }}>
                <dt style={{ color: 'var(--nrm-text-muted)', fontSize: '0.62rem' }}>PIXELS</dt>
                <dd style={{ margin: '2px 0 0', fontWeight: 600 }}>{megapixelsText}</dd>
              </div>
            </dl>
            <div style={{ marginTop: 'auto' }}>
              {renderGpuOrbitCard(
                'OPTICS CORE',
                connection.connected
                  ? `${modelText} · ${frame.renderMs !== null ? `${Math.round(frame.renderMs)} ms` : 'LIVE'}`
                  : 'CORE OFFLINE',
              )}
            </div>
          </div>
        )}
      </aside>
      <section className="pro-monitor-pane" aria-label="Preview monitor">
        <h1 className="visually-hidden">Pro Studio workspace</h1>
        {primarySource === null ? (
          <div
            className={`pro-drop-canvas${dragging ? ' pro-drop-canvas-active' : ''}`}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
          >
            <input
              ref={fileInputRef}
              type="file"
              tabIndex={-1}
              className="visually-hidden"
              accept={MEDIA_ACCEPT}
              multiple
              onChange={handleFileInputChange}
              aria-label="Choose video files from disk"
            />
            <h2>Drop a video to preview</h2>
            <p>Drag from Explorer, or browse. Scrub frames and compare the GPU render before you start.</p>
            <div className="pro-drop-actions">
              <button type="button" className="pro-btn-primary" onClick={handleBrowseClick}>Browse Video</button>
              <button type="button" className="pro-btn-tonal" onClick={onBrowseFolder}>Add Folder</button>
              <button type="button" className="pro-btn-ghost" onClick={() => setPasteOpen((open) => !open)} aria-expanded={pasteOpen}>
                Paste Path
              </button>
            </div>
            {pasteOpen && (
              <form className="pro-paste-form" onSubmit={handlePasteSubmit}>
                <input
                  type="text"
                  value={pastePath}
                  onChange={(event) => setPastePath(event.currentTarget.value)}
                  placeholder="Full path, e.g. F:\Videos\clip.mkv or F:\Videos\folder"
                  aria-label="Paste local video or folder path"
                  autoComplete="off"
                />
                <button type="submit" className="pro-btn-tonal" disabled={!pastePath.trim()}>Add path</button>
              </form>
            )}
            {dropNotice && <p className="pro-drop-notice" role="status">{dropNotice}</p>}
          </div>
        ) : (
          <>
            <header className="pro-monitor-header">
              <div className="pro-monitor-title">
                <h2>Preview Monitor</h2>
                <div style={{ display: 'flex', alignItems: 'center', gap: '4px', minWidth: 0 }}>
                  <span className="pro-source-name" title={primaryPath ?? undefined}>
                    {extractBaseName(primaryPath ?? '') || primaryPath}
                  </span>
                  {sources.length === 1 && primarySource && (
                    <button
                      type="button"
                      className="pro-chip-remove"
                      onClick={() => onRemoveSource(primarySource.id)}
                      aria-label={`Remove ${extractBaseName(primarySource.path) || primarySource.path}`}
                      title="Remove loaded clip"
                    >
                      <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" aria-hidden="true" focusable="false">
                        <path d="m7 7 10 10M17 7 7 17" />
                      </svg>
                    </button>
                  )}
                </div>
              </div>
              <div className="pro-hud" aria-label="Video and render details">
                <span className="pro-hud-pill">{resolutionText}</span>
                <span className="pro-hud-pill">{info?.codec ?? '—'}</span>
                <span className="pro-hud-pill">{info ? formatFps(info.fps) : '— fps'}</span>
                <span className="pro-hud-pill">{modelText}</span>
                <span className="pro-hud-pill">{frame.renderMs !== null ? `${Math.round(frame.renderMs)} ms` : '— ms'}</span>
                {frame.convertEstimate?.estimated_bytes ? (
                  <span className="pro-hud-pill">
                    Est. {formatBytes(frame.convertEstimate.estimated_bytes)}
                    {frame.convertEstimate.estimated_vmaf !== null ? ` · VMAF ${frame.convertEstimate.estimated_vmaf.toFixed(1)}` : ''}
                  </span>
                ) : null}
                <button
                  type="button"
                  className="pro-segment-btn"
                  aria-pressed={pickBlurMode}
                  disabled={!stages.demosaic && !instantDeblur}
                  title={
                    stages.demosaic || instantDeblur
                      ? 'Click directly on any mosaic or blurred/smudged spot in the video frame to target only that area'
                      : 'Enable Demosaic or Remove Blur to pick a target region on screen'
                  }
                  onClick={() => {
                    setPickBlurMode((active) => {
                      const next = !active
                      if (!next) {
                        pickAbortRef.current?.abort()
                        setPickLoading(false)
                      }
                      return next
                    })
                  }}
                  style={
                    pickBlurMode
                      ? {
                          display: 'inline-flex',
                          alignItems: 'center',
                          gap: '5px',
                          borderColor: '#22d3ee',
                          background: 'rgba(16, 185, 129, 0.18)',
                          color: '#67e8f9',
                          boxShadow: '0 0 10px rgba(34, 211, 238, 0.3)',
                          fontWeight: 600,
                        }
                      : {
                          display: 'inline-flex',
                          alignItems: 'center',
                          gap: '5px',
                          borderColor: 'var(--nrm-border-strong)',
                        }
                  }
                >
                  <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false">
                    <circle cx="12" cy="12" r="7" />
                    <path d="M12 2v4M12 18v4M2 12h4M18 12h4" />
                  </svg>
                  Pick Blur on Screen
                </button>
              </div>
              <div className="pro-view-switch" role="group" aria-label="View mode">
                {VIEW_MODES.map((option) => (
                  <button
                    key={option.id}
                    type="button"
                    className="pro-segment-btn"
                    aria-pressed={viewMode === option.id}
                    disabled={option.id === 'rendered' && frame.rendered === null}
                    onClick={() => {
                      if (option.id !== 'player' && playing) {
                        setPlaying(false)
                      }
                      setViewMode(option.id)
                    }}
                  >
                    {option.label}
                  </button>
                ))}
              </div>
              <div className="pro-zoom-switch" role="group" aria-label="Zoom">
                {ZOOM_LEVELS.map((level) => (
                  <button
                    key={level}
                    type="button"
                    className="pro-segment-btn"
                    aria-pressed={zoom === level}
                    onClick={() => setZoom(level)}
                  >
                    {`${level}%`}
                  </button>
                ))}
              </div>
            </header>

            <div className="pro-kinetic-ribbon" aria-label="3D pipeline stages">
              <span className="pro-kinetic-node pro-kinetic-node-active">01 Scout</span>
              <span className="pro-kinetic-connector" aria-hidden="true" />
              <span className={`pro-kinetic-node${stages.demosaic ? ' pro-kinetic-node-active' : ''}`}>02 Demosaic</span>
              <span className="pro-kinetic-connector" aria-hidden="true" />
              <span className={`pro-kinetic-node${instantDeblur || effectiveFaceInstant ? ' pro-kinetic-node-active' : ''}`}>03 Deblur &amp; Face</span>
              <span className="pro-kinetic-connector" aria-hidden="true" />
              <span className={`pro-kinetic-node${stages.upscale ? ' pro-kinetic-node-active' : ''}`}>04 Upscale</span>
              <span className="pro-kinetic-connector" aria-hidden="true" />
              <span className="pro-kinetic-node">05 Mux</span>
            </div>

            <div className="pro-dual-ribbon" aria-label="Dual bay pipeline stages">
              <span className="pro-dual-stage pro-dual-stage-active">01 Scout</span>
              <span className="pro-dual-arrow" aria-hidden="true">→</span>
              <span className={`pro-dual-stage${stages.demosaic ? ' pro-dual-stage-active' : ''}`}>02 Demosaic</span>
              <span className="pro-dual-arrow" aria-hidden="true">→</span>
              <span className={`pro-dual-stage${stages.upscale ? ' pro-dual-stage-active' : ''}`}>03 Upscale</span>
              <span className="pro-dual-arrow" aria-hidden="true">→</span>
              <span className="pro-dual-stage">04 Mux</span>
            </div>

            <div className="pro-instant-bar" role="toolbar" aria-label="Instant frame rendering controls">
              <button
                type="button"
                className="pro-btn-primary pro-render-btn"
                disabled={renderDisabled}
                onClick={() => void requestFrame(true, { switchToSplit: true })}
                title="Instantly render the current frame with all active AI stages and compare Before vs After"
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: '6px',
                  whiteSpace: 'nowrap',
                  minHeight: '30px',
                  padding: '4px 12px',
                  borderRadius: '999px',
                  fontSize: '0.78rem',
                  fontWeight: 700,
                }}
              >
                <svg viewBox="0 0 24 24" width="14" height="14" fill="currentColor" aria-hidden="true" focusable="false">
                  <path d="M13 2 4 14h6l-1 8 9-12h-6l1-8z" />
                </svg>
                {frame.status === 'loading'
                  ? (renderElapsedSec > 0 ? `Rendering… ${renderElapsedSec}s` : 'Rendering…')
                  : 'Render Frame'}
              </button>
              {frame.status === 'loading' && (
                <button
                  type="button"
                  className="pro-quick-pill"
                  onClick={handleCancelRender}
                  title="Cancel the active preview render"
                >
                  Cancel
                </button>
              )}
              <button
                type="button"
                className="pro-quick-pill"
                aria-pressed={stages.demosaic}
                onClick={() => handleStageToggle('demosaic')}
                title="Include Demosaic (kiyo-v4 / LTX) in instant frame render"
              >
                Demosaic
              </button>
              <button
                type="button"
                className="pro-quick-pill"
                aria-pressed={instantDeblur}
                onClick={() => setInstantDeblur((v) => !v)}
                title="Rescue localized smudged / prior-demosaiced or blurred regions only (uses Guided Re-Anchor LTX with kiyo-ltx-v1.2, or localized Restormer with kiyo-v4 — rest of video stays untouched)"
              >
                Remove Blur
              </button>
              <button
                type="button"
                className="pro-quick-pill"
                aria-pressed={effectiveFaceInstant}
                onClick={() => setInstantFaceOverride(!effectiveFaceInstant)}
                title="Include GFPGAN / CodeFormer Face Enhancement on the instant frame preview"
              >
                Face Restore
              </button>
              <button
                type="button"
                className="pro-quick-pill"
                aria-pressed={stages.upscale}
                onClick={() => handleStageToggle('upscale')}
                title="Include 4× / 2× AI Upscaling in instant frame render"
              >
                Upscale
              </button>
              <button
                type="button"
                className="pro-quick-pill"
                aria-pressed={effectiveSubtitleInstant}
                onClick={() => setInstantSubtitleOverride(!effectiveSubtitleInstant)}
                title="Include live Faster-Whisper subtitle preview around current timestamp"
              >
                Subtitles
              </button>
              {frame.sharpnessDeltaPct !== null && (
                <span className="pro-sharpness-chip" title="Measured Laplacian variance sharpness change">
                  {frame.sharpnessDeltaPct >= 0 ? `+${frame.sharpnessDeltaPct}%` : `${frame.sharpnessDeltaPct}%`} sharpness
                </span>
              )}
              {(mediaStream.status === 'loading' || mediaStream.status === 'preparing') && (
                <span className="pro-hud-pill" role="status">
                  {mediaStream.status === 'preparing' ? 'Preparing instant stream…' : 'Preparing stream…'}
                </span>
              )}
              <button
                type="button"
                className="pro-oled-controls-btn pro-drawer-toggle pro-quick-pill"
                aria-expanded={oledDrawerOpen}
                aria-pressed={oledDrawerOpen}
                onClick={() => setOledDrawerOpen((open) => !open)}
                title="Toggle pipeline controls drawer"
                style={activeLayout === 'oled-focus' ? { marginLeft: 'auto' } : { display: 'none' }}
              >
                <svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false">
                  <path d="M4 6h16M4 12h16M4 18h16" />
                  <circle cx="9" cy="6" r="2" fill="currentColor" />
                  <circle cx="15" cy="12" r="2" fill="currentColor" />
                  <circle cx="11" cy="18" r="2" fill="currentColor" />
                </svg>
                Controls
              </button>
            </div>

            <div
              ref={monitorStageRef}
              className="pro-monitor-stage"
              onDoubleClick={() => {
                if (!pickBlurMode) toggleFullscreen()
              }}
            >
              {frame.status === 'loading' && <div className="pro-instant-scan-beam" aria-hidden="true" />}

              {/* Always-mounted playable video layer: never unmounts when toggling Play or switching compare views */}
              <div
                onPointerDown={handlePanPointerDown}
                onPointerMove={handlePanPointerMove}
                onPointerUp={finishPanDrag}
                onPointerCancel={finishPanDrag}
                style={{
                  position: 'absolute',
                  inset: 0,
                  width: '100%',
                  height: '100%',
                  overflow: 'hidden',
                  opacity: showingVideo ? 1 : 0,
                  zIndex: showingVideo ? 2 : 0,
                  pointerEvents: showingVideo ? 'auto' : 'none',
                  cursor: panCursor,
                }}
              >
                <div
                  ref={showingVideo ? mediaBoxRef : undefined}
                  style={{
                    position: 'absolute',
                    inset: 0,
                    width: '100%',
                    height: '100%',
                    transform: zoomPanTransform,
                    transformOrigin: 'center center',
                  }}
                >
                  <video
                    ref={videoRef}
                    key={primaryPath ?? 'none'}
                    className="pro-native-video"
                    src={nativeSource ?? undefined}
                    playsInline
                    muted={muted}
                    preload="auto"
                    style={{
                      position: 'absolute',
                      inset: 0,
                      width: '100%',
                      height: '100%',
                      objectFit: 'contain',
                    }}
                    onClick={() => {
                      if (pickBlurMode) return
                      if (didPanMoveRef.current) {
                        didPanMoveRef.current = false
                        return
                      }
                      togglePlayback()
                    }}
                    onLoadedMetadata={(event) => {
                      const video = event.currentTarget
                      video.playbackRate = playbackRate
                      video.muted = muted
                      if (primaryPath) {
                        setNativeMeta({
                          path: primaryPath,
                          width: video.videoWidth,
                          height: video.videoHeight,
                        })
                      }
                      if (info && info.fps > 0 && frameIndex > 0) {
                        const targetTime = frameIndex / info.fps
                        if (Number.isFinite(targetTime)) {
                          try {
                            video.currentTime = targetTime
                          } catch {
                            // Ignore if media cannot seek yet.
                          }
                        }
                      }
                      if ((wantPlayRef.current || playing) && video.readyState >= 2 && video.paused) {
                        wantPlayRef.current = false
                        void video.play().catch((err) => {
                          if (err instanceof DOMException && err.name === 'AbortError') return
                          setPlaying(false)
                        })
                      }
                    }}
                    onLoadedData={(event) => {
                      const video = event.currentTarget
                      if ((wantPlayRef.current || playing) && video.paused) {
                        wantPlayRef.current = false
                        void video.play().catch((err) => {
                          if (err instanceof DOMException && err.name === 'AbortError') return
                          setPlaying(false)
                        })
                      }
                    }}
                    onCanPlay={(event) => {
                      const video = event.currentTarget
                      if ((wantPlayRef.current || playing) && video.paused) {
                        wantPlayRef.current = false
                        void video.play().catch((err) => {
                          if (err instanceof DOMException && err.name === 'AbortError') return
                          setPlaying(false)
                        })
                      }
                    }}
                    onError={handleVideoPlaybackError}
                    onTimeUpdate={(event) => syncFrameFromVideo(event.currentTarget)}
                    onSeeked={(event) => syncFrameFromVideo(event.currentTarget)}
                    onPlay={() => {
                      wantPlayRef.current = false
                      setPlaying(true)
                    }}
                    onPause={(event) => {
                      syncFrameFromVideo(event.currentTarget)
                      if (!wantPlayRef.current) {
                        setPlaying(false)
                      }
                    }}
                    onEnded={(event) => {
                      wantPlayRef.current = false
                      syncFrameFromVideo(event.currentTarget)
                      setPlaying(false)
                    }}
                  />
                  {showingVideo && renderArtifactOverlayLayer()}
                </div>
              </div>

              {streamPreparing && (
                <div
                  role="status"
                  aria-live="polite"
                  style={{
                    position: 'absolute',
                    inset: 0,
                    zIndex: 4,
                    display: 'grid',
                    placeItems: 'center',
                    background: 'radial-gradient(circle at center, rgba(14, 22, 38, 0.92), rgba(5, 8, 14, 0.96))',
                    pointerEvents: 'none',
                  }}
                >
                  <div
                    style={{
                      display: 'grid',
                      justifyItems: 'center',
                      gap: '10px',
                      padding: '18px 24px',
                      borderRadius: 'var(--nrm-radius-md, 10px)',
                      border: '1px solid var(--nrm-border-strong, rgba(125, 211, 252, 0.35))',
                      background: 'rgba(10, 16, 28, 0.85)',
                      color: 'var(--nrm-text-primary, #f0f6ff)',
                      textAlign: 'center',
                      maxWidth: '360px',
                    }}
                  >
                    <svg viewBox="0 0 24 24" width="26" height="26" fill="none" stroke="var(--nrm-accent, #38bdf8)" strokeWidth="2.2" strokeLinecap="round" aria-hidden="true">
                      <circle cx="12" cy="12" r="9" opacity="0.22" />
                      <path d="M12 3a9 9 0 0 1 9 9">
                        <animateTransform
                          attributeName="transform"
                          type="rotate"
                          from="0 12 12"
                          to="360 12 12"
                          dur="0.85s"
                          repeatCount="indefinite"
                        />
                      </path>
                    </svg>
                    <strong style={{ fontSize: '0.88rem', letterSpacing: '0.01em' }}>
                      Preparing instant stream…
                    </strong>
                    <span style={{ fontSize: '0.75rem', color: 'var(--nrm-text-muted, #93a7c6)' }}>
                      {mediaStream.message || 'Converting container for smooth browser-free playback.'}
                    </span>
                  </div>
                </div>
              )}

              {showingVideo && mediaStream.status === 'error' && (
                <div
                  role="alert"
                  style={{
                    position: 'absolute',
                    inset: nativeSource ? 'auto 12px 12px 12px' : 0,
                    zIndex: 4,
                    display: 'grid',
                    placeItems: 'center',
                    background: nativeSource ? 'transparent' : 'rgba(8, 12, 20, 0.94)',
                    pointerEvents: 'auto',
                  }}
                >
                  <div
                    style={{
                      display: 'flex',
                      flexWrap: 'wrap',
                      alignItems: 'center',
                      justifyContent: 'center',
                      gap: '10px',
                      padding: '12px 16px',
                      borderRadius: 'var(--nrm-radius-md, 8px)',
                      border: '1px solid var(--nrm-danger, #f43f5e)',
                      background: 'rgba(24, 10, 16, 0.94)',
                      color: '#ffe4e6',
                      fontSize: '0.8rem',
                      maxWidth: '480px',
                      textAlign: 'center',
                    }}
                  >
                    <span>{mediaStream.message || 'Could not prepare a playable video stream.'}</span>
                    {connection.connected && primaryPath && (
                      <button
                        type="button"
                        className="pro-btn-tonal"
                        onClick={handleRetryStream}
                        style={{ minHeight: '28px', padding: '2px 12px', fontSize: '0.75rem' }}
                      >
                        Retry Stream
                      </button>
                    )}
                  </div>
                </div>
              )}

              {/* Zero-cropping frame comparison overlay (hidden while playing or in Video mode) */}
              {showRenderedFrame && frame.original && (
                <div
                  className="pro-frame-viewport"
                  onPointerDown={viewMode === 'split' && zoom <= 100 ? undefined : handlePanPointerDown}
                  onPointerMove={viewMode === 'split' && zoom <= 100 ? undefined : handlePanPointerMove}
                  onPointerUp={finishPanDrag}
                  onPointerCancel={finishPanDrag}
                  style={{
                    position: 'absolute',
                    inset: 0,
                    width: '100%',
                    height: '100%',
                    display: showingVideo ? 'none' : 'block',
                    zIndex: 3,
                    overflow: 'hidden',
                    cursor: viewMode === 'split' && zoom <= 100 ? undefined : panCursor,
                  }}
                >
                  {viewMode === 'side' ? (
                    <div
                      className="pro-side-by-side"
                      style={{ position: 'absolute', inset: 0, width: '100%', height: '100%' }}
                    >
                      <figure style={{ minHeight: 0, minWidth: 0, width: '100%', height: '100%' }}>
                        <div style={{ position: 'relative', minHeight: 0, width: '100%', height: '100%', overflow: 'hidden' }}>
                          <div
                            ref={!showingVideo ? mediaBoxRef : undefined}
                            style={{
                              position: 'absolute',
                              inset: 0,
                              width: '100%',
                              height: '100%',
                              transform: zoomPanTransform,
                              transformOrigin: 'center center',
                            }}
                          >
                            <img
                              src={frame.original}
                              alt="Original decoded frame"
                              draggable={false}
                              style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', objectFit: 'contain' }}
                            />
                            {!showingVideo && renderArtifactOverlayLayer()}
                          </div>
                        </div>
                        <figcaption>Original</figcaption>
                      </figure>
                      <figure style={{ minHeight: 0, minWidth: 0, width: '100%', height: '100%' }}>
                        <div style={{ position: 'relative', minHeight: 0, width: '100%', height: '100%', overflow: 'hidden' }}>
                          <div
                            style={{
                              position: 'absolute',
                              inset: 0,
                              width: '100%',
                              height: '100%',
                              transform: zoomPanTransform,
                              transformOrigin: 'center center',
                            }}
                          >
                            {frame.rendered ? (
                              <img
                                src={frame.rendered}
                                alt="Rendered frame"
                                draggable={false}
                                style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', objectFit: 'contain' }}
                              />
                            ) : (
                              <div className="pro-render-placeholder" style={{ position: 'absolute', inset: 0 }}>
                                Render to compare
                              </div>
                            )}
                          </div>
                        </div>
                        <figcaption>Rendered</figcaption>
                      </figure>
                    </div>
                  ) : (
                    <div
                      className="pro-frame-zoom"
                      style={{
                        position: 'relative',
                        width: '100%',
                        height: '100%',
                        transform: zoomPanTransform,
                        transformOrigin: 'center center',
                      }}
                    >
                      {viewMode === 'split' && frame.rendered ? (
                        <div
                          ref={!showingVideo ? mediaBoxRef : undefined}
                          className="pro-wipe"
                          style={{ position: 'absolute', inset: 0, width: '100%', height: '100%' }}
                          onPointerDown={(event) => {
                            if (!pickBlurMode && zoom <= 100) handleWipePointer(event, 'down')
                          }}
                          onPointerMove={(event) => {
                            if (!pickBlurMode && zoom <= 100) handleWipePointer(event, 'move')
                          }}
                          onPointerUp={finishWipeDrag}
                          onPointerCancel={finishWipeDrag}
                        >
                          <img
                            className="pro-wipe-base"
                            src={frame.rendered}
                            alt="Rendered frame"
                            draggable={false}
                            style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', objectFit: 'contain' }}
                          />
                          <div
                            ref={wipeOverlayRef}
                            className="pro-wipe-overlay"
                            style={{
                              position: 'absolute',
                              inset: 0,
                              width: '100%',
                              height: '100%',
                              clipPath: `inset(0 ${100 - splitPercent}% 0 0)`,
                            }}
                          >
                            <img
                              src={frame.original}
                              alt="Original decoded frame"
                              draggable={false}
                              style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', objectFit: 'contain' }}
                            />
                          </div>
                          <div
                            ref={wipeHandleRef}
                            className="pro-wipe-handle"
                            style={{ left: `${splitPercent}%`, transform: 'translateX(-1px)' }}
                            aria-hidden="true"
                          />
                          {!showingVideo && renderArtifactOverlayLayer()}
                        </div>
                      ) : viewMode === 'rendered' && frame.rendered ? (
                        <div
                          ref={!showingVideo ? mediaBoxRef : undefined}
                          style={{ position: 'absolute', inset: 0, width: '100%', height: '100%' }}
                        >
                          <img
                            src={frame.rendered}
                            alt="Rendered frame"
                            draggable={false}
                            style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', objectFit: 'contain' }}
                          />
                          {!showingVideo && renderArtifactOverlayLayer()}
                        </div>
                      ) : (
                        <div
                          ref={!showingVideo ? mediaBoxRef : undefined}
                          style={{ position: 'absolute', inset: 0, width: '100%', height: '100%' }}
                        >
                          <img
                            src={frame.original}
                            alt="Original decoded frame"
                            draggable={false}
                            style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', objectFit: 'contain' }}
                          />
                          {!showingVideo && renderArtifactOverlayLayer()}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              )}

              {frame.subtitleText && (
                <div className="pro-subtitle-overlay" role="status" aria-label="Instant subtitle preview" style={{ zIndex: 7 }}>
                  {frame.subtitleLanguage ? `[${frame.subtitleLanguage.toUpperCase()}] ` : ''}{frame.subtitleText}
                </div>
              )}

              {pickBlurMode && !pickToast && (
                <div
                  role="status"
                  style={{
                    position: 'absolute',
                    top: '10px',
                    left: '10px',
                    zIndex: 8,
                    padding: '6px 10px',
                    borderRadius: 'var(--nrm-radius-sm)',
                    border: '1px solid rgba(34, 211, 238, 0.7)',
                    background: 'rgba(8, 18, 28, 0.88)',
                    color: '#a5f3fc',
                    fontSize: '0.75rem',
                    pointerEvents: 'none',
                  }}
                >
                  {pickLoading
                    ? 'Identifying blur/mosaic at clicked spot…'
                    : 'Click directly on any mosaic or blurred area on the frame to select it for whole-video removal'}
                </div>
              )}

              {pickToast && (
                <div
                  role="status"
                  style={{
                    position: 'absolute',
                    top: '10px',
                    left: '10px',
                    right: '10px',
                    zIndex: 9,
                    display: 'flex',
                    flexWrap: 'wrap',
                    alignItems: 'center',
                    gap: '8px',
                    padding: '8px 12px',
                    borderRadius: 'var(--nrm-radius-sm)',
                    border: pickToast.kind === 'matched'
                      ? '1px solid #34d399'
                      : '1px solid var(--nrm-border-strong)',
                    background: 'rgba(8, 18, 28, 0.94)',
                    color: pickToast.kind === 'matched' ? '#a7f3d0' : 'var(--nrm-viewer-text)',
                    fontSize: '0.75rem',
                    boxShadow: '0 4px 16px rgba(0, 0, 0, 0.45)',
                  }}
                >
                  <span style={{ flex: '1 1 220px' }}>{pickToast.message}</span>
                  {pickToast.manualTarget && (
                    <button
                      type="button"
                      className="pro-btn-tonal"
                      onClick={() => {
                        const target = pickToast.manualTarget
                        if (!target) return
                        const manualBox = manualSmudgeBoxFromPoint(
                          target.xNorm,
                          target.yNorm,
                          target.frameWidth,
                          target.frameHeight,
                        )
                        applyPickedArtifactSelection({
                          artifactType: 'prior_demosaic_smear',
                          label: 'Prior-Demosaic / Smeared Patch (Manual Target)',
                          confidence: 1.0,
                          box: manualBox,
                          frameWidth: target.frameWidth,
                          frameHeight: target.frameHeight,
                          frameIndex: target.frameIndex,
                        })
                      }}
                      style={{ minHeight: '26px', padding: '2px 10px', fontSize: '0.75rem' }}
                    >
                      Target Clicked Smudge Area
                    </button>
                  )}
                  {activeHighlight && (
                    <button
                      type="button"
                      className="pro-btn-ghost"
                      onClick={() => {
                        setPickedHighlight(null)
                        setPickToast(null)
                      }}
                      style={{ minHeight: '26px', padding: '2px 8px', fontSize: '0.75rem' }}
                    >
                      Clear Target
                    </button>
                  )}
                  {pickToast.canOpenPicker && (
                    <button
                      type="button"
                      className="pro-btn-tonal"
                      onClick={() => setArtifactPickerOpen(true)}
                      style={{ minHeight: '26px', padding: '2px 10px', fontSize: '0.75rem' }}
                    >
                      View / Edit All Blur Types
                    </button>
                  )}
                  <button
                    type="button"
                    className="pro-btn-ghost"
                    aria-label="Dismiss blur pick notice"
                    onClick={() => setPickToast(null)}
                    style={{ minHeight: '24px', padding: '0 6px', fontSize: '0.75rem' }}
                  >
                    ×
                  </button>
                </div>
              )}

              {viewMode === 'split' && frame.rendered && !showingVideo && (
                <input
                  type="range"
                  className="pro-wipe-slider"
                  min={SPLIT_MIN}
                  max={SPLIT_MAX}
                  value={splitPercent}
                  style={{ zIndex: 6 }}
                  onChange={(event) => {
                    const nextPercent = clampSplitPercent(Number(event.currentTarget.value))
                    wipePercentRef.current = nextPercent
                    setSplitPercent(nextPercent)
                  }}
                  aria-label="Before and after split position"
                />
              )}
            </div>

            {sources.length > 1 ? sourceStrip : null}

            <div className="pro-timeline-bar">
              <div className="pro-timeline-transport">
                <button
                  type="button"
                  className="pro-icon-btn"
                  onClick={() => stepFrame(-Math.max(1, Math.round((info?.fps ?? 24) * 5)))}
                  disabled={!info}
                  aria-label="Jump back five seconds"
                >
                  -5s
                </button>
                <button type="button" className="pro-icon-btn" onClick={() => stepFrame(-1)} disabled={!info} aria-label="Step back one frame">
                  -1f
                </button>
                <button
                  type="button"
                  className="pro-btn-tonal"
                  onClick={togglePlayback}
                  disabled={!info && !nativeSource}
                  style={{ display: 'inline-flex', alignItems: 'center', gap: '6px', whiteSpace: 'nowrap' }}
                >
                  <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false">
                    {playing ? <path d="M9 6v12M15 6v12" /> : <path d="m8 5 11 7-11 7z" />}
                  </svg>
                  {playing ? 'Pause' : 'Play'}
                </button>
                <button type="button" className="pro-icon-btn" onClick={() => stepFrame(1)} disabled={!info} aria-label="Step forward one frame">
                  +1f
                </button>
                <button
                  type="button"
                  className="pro-icon-btn"
                  onClick={() => stepFrame(Math.max(1, Math.round((info?.fps ?? 24) * 5)))}
                  disabled={!info}
                  aria-label="Jump forward five seconds"
                >
                  +5s
                </button>
                <select
                  aria-label="Playback speed"
                  className="pro-playback-rate-select"
                  value={String(playbackRate)}
                  onChange={(event) => setPlaybackRate(Number(event.currentTarget.value))}
                >
                  <option value="0.5">0.5×</option>
                  <option value="1">1×</option>
                  <option value="1.5">1.5×</option>
                  <option value="2">2×</option>
                </select>
                <button
                  type="button"
                  className="pro-icon-btn"
                  aria-pressed={muted}
                  aria-label={muted ? 'Unmute audio' : 'Mute audio'}
                  onClick={() => setMuted((v) => !v)}
                >
                  {muted ? 'Muted' : 'Audio'}
                </button>
                <button
                  type="button"
                  className="pro-icon-btn"
                  aria-pressed={isFullscreen}
                  aria-label={isFullscreen ? 'Exit fullscreen' : 'Enter fullscreen'}
                  title={isFullscreen ? 'Exit fullscreen' : 'Fullscreen preview'}
                  onClick={toggleFullscreen}
                >
                  <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false">
                    {isFullscreen
                      ? <path d="M9 4v5H4M15 4v5h5M4 15h5v5M20 15h-5v5" />
                      : <path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5" />}
                  </svg>
                </button>
                <span className="pro-timecode" style={{ whiteSpace: 'nowrap', fontVariantNumeric: 'tabular-nums' }}>{formatFrameReadout(frameIndex, info?.frameCount ?? null, info?.fps ?? 0)}</span>
                <label
                  className="pro-auto-render"
                  style={{ display: 'inline-flex', alignItems: 'center', gap: '5px', whiteSpace: 'nowrap', fontSize: '0.75rem', marginLeft: 'auto' }}
                >
                  <input type="checkbox" checked={autoRender} onChange={(event) => setAutoRender(event.currentTarget.checked)} />
                  Auto-render on scrub
                </label>
                <span
                  className={`pro-timeline-note${frame.status === 'error' ? ' pro-timeline-note-error' : ''}`}
                  role="status"
                  title={timelineNote}
                  style={{
                    flex: '0 1 240px',
                    fontSize: '0.75rem',
                    overflow: 'hidden',
                    textOverflow: 'ellipsis',
                    whiteSpace: 'nowrap',
                  }}
                >
                  {timelineNote}
                </span>
              </div>
              <input
                type="range"
                className="pro-frame-scrubber"
                min={0}
                max={maxFrame}
                value={info ? frameIndex : 0}
                disabled={!info}
                onChange={(event) => {
                  wantPlayRef.current = false
                  setPlaying(false)
                  const nextFrame = clampFrame(Number(event.currentTarget.value), maxFrame)
                  setFrameIndex(nextFrame)
                  seekVideoToFrame(nextFrame)
                }}
                aria-label="Frame scrubber"
              />
            </div>
            <div className="pro-span-track-slot">
              {spanTrackSlot !== undefined ? spanTrackSlot : (
                <MosaicSpanTrack
                  connection={connection}
                  jobId={activeScanJobId ?? null}
                  totalFrames={info?.frameCount ?? 0}
                  currentFrame={frameIndex}
                  onSeekFrame={(targetFrame) => {
                    setPlaying(false)
                    const nextFrame = clampFrame(targetFrame, maxFrame)
                    setFrameIndex(nextFrame)
                    seekVideoToFrame(nextFrame)
                  }}
                />
              )}
            </div>
          </>
        )}
        {primarySource === null && sourceStrip}
      </section>

      <aside className="pro-inspector-pane" aria-label="Pipeline controls">
        <section className="pro-profiles-bar" aria-label="Saved profiles">
          <div className="pro-profiles-head">
            <h3>Saved Profiles</h3>
            <div style={{ display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
              <button
                type="button"
                className="pro-btn-ghost"
                onClick={handleResetDefaults}
                title="Reset pipeline and output settings to defaults"
              >
                Reset Defaults
              </button>
              <button
                type="button"
                className="pro-btn-ghost"
                aria-expanded={saveOpen}
                onClick={() => {
                  setSaveOpen((open) => !open)
                  setSaveError(null)
                }}
              >
                + Save Profile
              </button>
            </div>
          </div>
          <ul className="pro-profile-chips">
            {profiles.map((profile) => (
              <li key={profile.id} className={`pro-profile-chip-wrap${profile.builtin ? '' : ' pro-profile-chip-custom'}`}>
                <button
                  type="button"
                  className="pro-profile-chip"
                  title={profile.description}
                  onClick={() => onApplyProfile(profile)}
                >
                  {profile.name}
                </button>
                {!profile.builtin && (
                  <button
                    type="button"
                    className="pro-profile-delete"
                    aria-label={`Delete profile ${profile.name}`}
                    onClick={() => handleDeleteProfile(profile.id)}
                  >
                    <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" aria-hidden="true" focusable="false">
                      <path d="m7 7 10 10M17 7 7 17" />
                    </svg>
                  </button>
                )}
              </li>
            ))}
          </ul>
          {saveOpen && (
            <form className="pro-save-form" onSubmit={handleSaveProfile}>
              <input
                type="text"
                value={saveName}
                onChange={(event) => setSaveName(event.currentTarget.value)}
                placeholder="Profile name"
                aria-label="Profile name"
                maxLength={60}
                autoFocus
              />
              <button type="submit" className="pro-btn-tonal" disabled={!saveName.trim()}>Save</button>
              {saveError && <p className="pro-save-error" role="alert">{saveError}</p>}
            </form>
          )}
        </section>

        <div className="pro-mode-row">
          <span className="pro-mode-pill" aria-live="polite">{pipelineLabel}</span>
        </div>

        <div className="pro-stage-cards">
          <StageCard
            title="Demosaic"
            summary={formatRestorationSummary(restorationSpecialistsValue)}
            enabled={stages.demosaic}
            locked={stages.demosaic && !(stages.upscale || stages.subtitles)}
            onToggle={() => handleStageToggle('demosaic')}
            switchLabel="Demosaic switch"
          >
            <input
              ref={refFaceInputRef}
              type="file"
              accept=".png,.jpg,.jpeg,.webp,image/png,image/jpeg,image/webp"
              hidden
              tabIndex={-1}
              aria-hidden="true"
              onChange={handleReferenceFaceFileInput}
            />
            <RestorationSpecialistsPanel
              value={restorationSpecialistsValue}
              onChange={handleRestorationSpecialistsChange}
              ltxAcknowledged={ltxAcknowledged}
              onPickReferenceFace={triggerPickReferenceFace}
              onRemoveReferenceFace={clearReferenceFace}
              gpuReadiness={restorationGpuReadiness}
            />
            {primaryPath && (
              <div style={{ display: 'grid', gap: 'var(--nrm-space-2)' }}>
                <div style={{ display: 'flex', justifyContent: 'flex-end' }}>
                  <button
                    type="button"
                    className="pro-btn-ghost"
                    disabled={!connection.connected}
                    onClick={() => setArtifactPickerOpen(true)}
                  >
                    Open Detected Blurs Modal
                  </button>
                </div>
                <ArtifactTypePickerModal
                  variant="inline"
                  defaultExpanded={false}
                  report={artifactSample.report}
                  loading={artifactSample.status === 'loading'}
                  error={artifactSample.error}
                  selectedTypes={restorationSettings.selected_artifact_types ?? null}
                  onChangeSelectedTypes={(nextTypes) =>
                    onRestorationSettingsChange({
                      ...restorationSettings,
                      selected_artifact_types: nextTypes,
                    })
                  }
                  onSampleFrames={(opts) => {
                    if (primaryPath) void runArtifactSample(primaryPath, opts)
                  }}
                  disabled={!connection.connected}
                />
              </div>
            )}
            <SelectField
              label="Model"
              ariaLabel="Demosaic model"
              value={restorationOption.value}
              options={restorationOption.options}
              onChange={(value) => {
                const model = RESTORATION_MODEL_IDS.find((candidate) => candidate === value)
                if (model) {
                  const nextPerf: PerformanceMode = model === 'kiyo-ltx-v1.2'
                    ? 'cinema'
                    : activePerformanceMode === 'cinema'
                      ? 'balanced'
                      : activePerformanceMode
                  if (nextPerf !== activePerformanceMode) {
                    if (onPerformanceModeChange) onPerformanceModeChange(nextPerf)
                    else setLocalPerformanceMode(nextPerf)
                  }
                  onRestorationSettingsChange({ ...restorationSettings, model_id: model })
                }
              }}
            />
            <SelectField
              label="Strategy"
              ariaLabel="Demosaic strategy"
              value={restorationSettings.rescue_mode}
              options={RESCUE_OPTIONS}
              onChange={(value) => {
                const rescue = RESCUE_MODES.find((candidate) => candidate === value)
                if (rescue) onRestorationSettingsChange({ ...restorationSettings, rescue_mode: rescue })
              }}
            />
            <SelectField
              label="Sensitivity"
              ariaLabel="Demosaic sensitivity"
              value={restorationSettings.sensitivity}
              options={SENSITIVITY_OPTIONS}
              onChange={(value) => {
                const sensitivity = SENSITIVITIES.find((candidate) => candidate === value)
                if (sensitivity) onRestorationSettingsChange({ ...restorationSettings, sensitivity })
              }}
            />
            <SelectField
              label="Quantization"
              ariaLabel="Demosaic quantization"
              value={restorationSettings.quantization}
              options={QUANTIZATION_OPTIONS}
              disabled={!isLtxSelected}
              title={isLtxSelected ? undefined : 'Applies only to the isolated kiyo-ltx-v1.2 worker.'}
              onChange={(value) => {
                const quantization = QUANTIZATIONS.find((candidate) => candidate === value)
                if (quantization) onRestorationSettingsChange({ ...restorationSettings, quantization })
              }}
            />
            {!isLtxSelected ? (
              <p style={{ margin: 0, fontSize: '0.75rem', color: 'var(--nrm-text-muted)' }}>
                Quantization applies only to the isolated LTX worker (kiyo-ltx-v1.2); native kiyo-v4 runs directly.
              </p>
            ) : (
              <div
                role="note"
                aria-label="LTX-2.x non-commercial license notice"
                style={{
                  display: 'grid',
                  gap: 'var(--nrm-space-2)',
                  padding: 'var(--nrm-space-2)',
                  border: '1px solid var(--nrm-warning)',
                  borderRadius: 'var(--nrm-radius-sm)',
                  background: 'var(--nrm-bg-panel)',
                  fontSize: '0.75rem',
                  color: 'var(--nrm-text-primary)',
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 'var(--nrm-space-2)' }}>
                  <strong style={{ color: 'var(--nrm-warning)' }}>Non-Commercial §2.2 opt-in required</strong>
                  <button
                    type="button"
                    className="pro-link-btn"
                    onClick={() => {
                      if (onPerformanceModeChange) onPerformanceModeChange('balanced')
                      else setLocalPerformanceMode('balanced')
                      onRestorationSettingsChange({ ...restorationSettings, model_id: 'kiyo-v4' })
                    }}
                  >
                    Use free kiyo-v4
                  </button>
                </div>
                <p style={{ margin: 0, color: 'var(--nrm-text-muted)', lineHeight: 1.4 }}>
                  kiyo-ltx-v1.2 uses LTX-2.x weights licensed for personal, non-commercial use only. Outputs are machine-generated video reconstructions.
                </p>
                <label className="pro-auto-render" style={{ fontSize: '0.75rem', alignItems: 'flex-start' }}>
                  <input
                    type="checkbox"
                    checked={ltxAcknowledged}
                    aria-label="Acknowledge LTX-2.x non-commercial §2.2 terms"
                    onChange={(event) => {
                      const nextAck = event.currentTarget.checked
                      setLtxAckLocal(nextAck)
                      onRestorationSettingsChange({
                        ...restorationSettings,
                        non_commercial_accepted: nextAck,
                      })
                    }}
                  />
                  <span>I acknowledge LTX-2.x Non-Commercial §2.2 terms and machine-generated output disclosure.</span>
                </label>
              </div>
            )}
          </StageCard>

          <StageCard
            title="AI Upscale"
            summary={`${formatScale(scaleFactorOf(upscaleSettings.scale))}× · ${upscaleSettings.model_id}`}
            enabled={stages.upscale}
            locked={stages.upscale && !(stages.demosaic || stages.subtitles)}
            onToggle={() => handleStageToggle('upscale')}
            switchLabel="AI Upscale switch"
          >
            <SelectField
              label="Model"
              ariaLabel="Upscale model"
              value={upscaleModelOption.value}
              options={upscaleModelOption.options}
              onChange={(value) => {
                const nextFamily = value === 'auto' || value.startsWith('fast.') ? 'fast' : upscaleSettings.family
                onUpscaleSettingsChange({ ...upscaleSettings, model_id: value, family: nextFamily })
              }}
            />
            <SelectField
              label="Scale"
              ariaLabel="Upscale scale"
              value={String(scaleFactorOf(upscaleSettings.scale))}
              options={SCALE_OPTIONS}
              onChange={(value) => {
                const factor = SCALE_FACTORS.find((candidate) => String(candidate) === value)
                if (factor) onUpscaleSettingsChange({ ...upscaleSettings, scale: { kind: 'factor', value: factor } })
              }}
            />
            <SelectField
              label="Quality"
              ariaLabel="Upscale quality"
              value={upscaleSettings.quality_preset}
              options={QUALITY_OPTIONS}
              onChange={(value) => {
                const preset = QUALITY_PRESETS.find((candidate) => candidate === value)
                if (preset) {
                  const keepFast = upscaleSettings.model_id === 'auto' || upscaleSettings.model_id.startsWith('fast.')
                  onUpscaleSettingsChange({
                    ...upscaleSettings,
                    quality_preset: preset,
                    family: keepFast ? 'fast' : PRESET_FAMILY_MAP[preset],
                  })
                }
              }}
            />
            <SelectField
              label="Precision"
              ariaLabel="Upscale precision"
              value={upscaleSettings.precision ?? 'auto'}
              options={UPSCALE_PRECISION_OPTIONS}
              onChange={(value) => {
                if (value === 'auto' || value === 'fp16' || value === 'fp32') {
                  onUpscaleSettingsChange({ ...upscaleSettings, precision: value })
                }
              }}
            />
          </StageCard>

          <StageCard
            title="Subtitles"
            summary={`${subtitleWorkflow.checkpoint} · ${subtitleWorkflow.device}`}
            enabled={stages.subtitles}
            locked={stages.subtitles && !(stages.demosaic || stages.upscale)}
            onToggle={() => handleStageToggle('subtitles')}
            switchLabel="Subtitles switch"
          >
            <div className="pro-subtitle-info">
              <span className="pro-info-pill">Auto-detect → English SRT</span>
              <span className="pro-checkpoint">Free MIT · Faster-Whisper</span>
            </div>
            <SelectField
              label="Whisper model"
              ariaLabel="Subtitle Whisper model"
              value={whisperModelOption.value}
              options={whisperModelOption.options}
              onChange={(value) => {
                onSubtitleWorkflowChange({
                  ...subtitleWorkflow,
                  checkpoint: value as SubtitleWorkflowSettings['checkpoint'],
                })
              }}
            />
            <SelectField
              label="Device"
              ariaLabel="Subtitle device"
              value={subtitleWorkflow.device}
              options={SUBTITLE_DEVICE_OPTIONS}
              onChange={(value) => {
                const device = SUBTITLE_DEVICES.find((candidate) => candidate === value)
                if (device) onSubtitleWorkflowChange({ ...subtitleWorkflow, device })
              }}
            />
            <SelectField
              label="Task"
              ariaLabel="Subtitle task"
              value={subtitleWorkflow.task ?? 'auto'}
              options={SUBTITLE_TASK_OPTIONS}
              onChange={(value) => {
                const nextTask: SubtitleWorkflowSettings['task'] =
                  value === 'transcribe' || value === 'translate' ? value : undefined
                onSubtitleWorkflowChange({ ...subtitleWorkflow, task: nextTask })
              }}
            />
            <label className="pro-field">
              <span className="pro-field-label">Source language</span>
              <input
                type="text"
                aria-label="Subtitle source language"
                value={subtitleWorkflow.source_language ?? 'auto'}
                placeholder="auto (or ISO code, e.g. ja, en, es)"
                onChange={(event) => {
                  const raw = event.currentTarget.value.trim()
                  onSubtitleWorkflowChange({
                    ...subtitleWorkflow,
                    source_language: raw.length === 0 ? 'auto' : raw,
                  })
                }}
              />
            </label>
            <label className="pro-auto-render" style={{ fontSize: '0.8125rem' }}>
              <input
                type="checkbox"
                checked={vadFilterEnabled}
                aria-label="Enable VAD speech filter"
                onChange={(event) => {
                  onSubtitleWorkflowChange({
                    ...subtitleWorkflow,
                    vad_filter: event.currentTarget.checked,
                  })
                }}
              />
              <span>VAD filter</span>
            </label>
            <label className="pro-auto-render" style={{ fontSize: '0.8125rem' }}>
              <input
                type="checkbox"
                checked={saveSrtSidecar}
                aria-label="Save .srt sidecar file"
                onChange={(event) => {
                  onSubtitleWorkflowChange({
                    ...subtitleWorkflow,
                    sidecar_srt: event.currentTarget.checked,
                  })
                }}
              />
              <span>Save .srt sidecar</span>
            </label>
          </StageCard>

          <ConvertStageCard
            enabled={convertActive}
            onToggle={handleConvertToggle}
            settings={convertSettings}
            onChange={handleConvertSettingsChange}
            sourceSizeBytes={info?.sizeBytes ?? null}
            estimate={
              frame.convertEstimate
              && frame.convertEstimate.estimated_bytes !== null
              && frame.convertEstimate.estimated_ratio !== null
                ? {
                    estimated_bytes: frame.convertEstimate.estimated_bytes,
                    estimated_ratio: frame.convertEstimate.estimated_ratio,
                    estimated_vmaf: frame.convertEstimate.estimated_vmaf,
                    estimated_xpsnr: frame.convertEstimate.estimated_xpsnr,
                    chosen_crf: frame.convertEstimate.chosen_crf,
                    encoder: frame.convertEstimate.encoder ?? convertSettings.codec,
                    vmaf_floor_warning: frame.convertEstimate.vmaf_floor_warning ?? null,
                  }
                : null
            }
            availableEncoders={availableVideoEncoders}
            postProcessContext={
              convertActive && (stages.demosaic || stages.upscale)
                ? 'Compresses output after Demosaic / Upscale'
                : null
            }
          />
        </div>

        <section className="pro-output-row" aria-label="Output settings">
          <SelectField
            label="Container"
            ariaLabel="Output container"
            value={outputSettings.container}
            options={CONTAINER_OPTIONS}
            onChange={(value) => {
              const container = OUTPUT_CONTAINERS.find((candidate) => candidate === value)
              if (container) onOutputSettingsChange({ ...outputSettings, container })
            }}
          />
          <SelectField
            label="Codec"
            ariaLabel="Output codec"
            value={outputSettings.codec}
            options={CODEC_OPTIONS}
            onChange={(value) => {
              const codec = OUTPUT_CODECS.find((candidate) => candidate === value)
              if (codec) onOutputSettingsChange({ ...outputSettings, codec })
            }}
          />
          <div className="pro-field-wide">
            <SelectField
              label="Encoder"
              ariaLabel="Output encoder"
              value={outputEncoder}
              options={ENCODER_OPTIONS}
              onChange={(value) => {
                const encoder = OUTPUT_ENCODER_VALUES.find((candidate) => candidate === value)
                if (encoder) {
                  onOutputSettingsChange({ ...outputSettings, encoder_preference: encoder })
                }
              }}
            />
          </div>
          <div className="pro-field-wide">
            <SelectField
              id="nirmal-splice-mode"
              label="Smart Splicing"
              ariaLabel="Smart Splicing"
              ariaDescribedBy="nirmal-splice-mode-help"
              value={spliceMode}
              options={SPLICE_MODE_OPTIONS}
              onChange={(value) => {
                const nextSplice = SPLICE_MODES.find((candidate) => candidate === value)
                if (nextSplice) {
                  onOutputSettingsChange({ ...outputSettings, splice_mode: nextSplice })
                }
              }}
            />
            <p
              id="nirmal-splice-mode-help"
              style={{ margin: '4px 0 0', fontSize: '0.75rem', color: 'var(--nrm-text-muted)', lineHeight: 1.35 }}
            >
              {SPLICE_HELPER_COPY}
            </p>
            {spliceModeNote && (
              <p
                role="note"
                style={{ margin: '4px 0 0', fontSize: '0.75rem', color: 'var(--nrm-text-primary)', lineHeight: 1.35 }}
              >
                {spliceModeNote}
              </p>
            )}
          </div>
          <label className="pro-field pro-field-wide">
            <span className="pro-field-label">Output folder</span>
            <div className="pro-folder-input">
              <input
                type="text"
                value={outputSettings.output_root}
                placeholder="Output folder"
                aria-label="Output folder"
                onChange={(event) => onOutputSettingsChange({ ...outputSettings, output_root: event.currentTarget.value })}
              />
              <button type="button" className="pro-btn-tonal" onClick={onBrowseOutputRoot}>Browse</button>
            </div>
          </label>
        </section>

        <footer className="pro-inspector-footer">
          <p className="pro-footer-hint" role="status" title={hint}>{hint}</p>
          <div className="pro-footer-actions">
            <button type="button" className="pro-start-btn" disabled={startDisabled} onClick={onStartSingle}>
              <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false">
                <path d="m8 5 11 7-11 7z" />
              </svg>
              Start Job
            </button>
            <button type="button" className="pro-btn-tonal" disabled={!effectiveCanSubmit || sources.length === 0} onClick={onSubmitBatch}>
              {`Submit Batch (${sources.length})`}
            </button>
          </div>
        </footer>
      </aside>
      {primaryPath && (
        <ArtifactTypePickerModal
          variant="modal"
          open={artifactPickerOpen}
          report={artifactSample.report}
          loading={artifactSample.status === 'loading'}
          error={artifactSample.error}
          selectedTypes={restorationSettings.selected_artifact_types ?? null}
          onChangeSelectedTypes={(nextTypes) =>
            onRestorationSettingsChange({
              ...restorationSettings,
              selected_artifact_types: nextTypes,
            })
          }
          onSampleFrames={(opts) => {
            if (primaryPath) void runArtifactSample(primaryPath, opts)
          }}
          onApply={() => setArtifactPickerOpen(false)}
          onClose={() => setArtifactPickerOpen(false)}
          disabled={!connection.connected}
        />
      )}
    </div>
  )
}

function StageCard({
  title,
  summary,
  enabled,
  locked,
  onToggle,
  switchLabel,
  children,
}: {
  title: string
  summary: string
  enabled: boolean
  locked: boolean
  onToggle: () => void
  switchLabel: string
  children: ReactNode
}) {
  return (
    <section className={`pro-stage-card${enabled ? ' pro-stage-card-on' : ''}`} aria-label={title}>
      <div className="pro-stage-card-head">
        <div>
          <h3>{title}</h3>
          <p>{enabled ? summary : 'Off'}</p>
        </div>
        <button
          type="button"
          role="switch"
          aria-checked={enabled}
          aria-label={switchLabel}
          className="pro-switch"
          disabled={locked}
          title={locked ? 'At least one stage must stay on.' : undefined}
          onClick={onToggle}
        >
          <span className="pro-switch-knob" aria-hidden="true" />
        </button>
      </div>
      {enabled && <div className="pro-stage-card-body">{children}</div>}
    </section>
  )
}

function SelectField({
  id,
  label,
  ariaLabel,
  ariaDescribedBy,
  value,
  options,
  disabled,
  title,
  onChange,
}: {
  id?: string
  label: string
  ariaLabel: string
  ariaDescribedBy?: string
  value: string
  options: SelectOption[]
  disabled?: boolean
  title?: string
  onChange: (value: string) => void
}) {
  return (
    <label className="pro-field" htmlFor={id} title={title}>
      <span className="pro-field-label">{label}</span>
      <select
        id={id}
        value={value}
        aria-label={ariaLabel}
        aria-describedby={ariaDescribedBy}
        disabled={disabled}
        onChange={(event) => onChange(event.currentTarget.value)}
      >
        {options.map((option) => (
          <option key={option.value} value={option.value}>
            {option.label}
          </option>
        ))}
      </select>
    </label>
  )
}

function ensureOption(options: SelectOption[], value: string): { value: string; options: SelectOption[] } {
  if (options.some((option) => option.value === value)) return { value, options }
  return { value, options: [{ value, label: value }, ...options] }
}

function withInstalledBadge(options: SelectOption[], readyIds?: readonly string[]): SelectOption[] {
  if (!readyIds || readyIds.length === 0) return options
  const readySet = new Set(readyIds.map((id) => id.trim()).filter((id) => id.length > 0))
  return options.map((option) => {
    if (option.value === 'auto' || !readySet.has(option.value)) return option
    return { ...option, label: `${option.label} (Installed)` }
  })
}

function isBrowserNativeContainer(path: string | null, info: PreviewVideoInfo | null): boolean {
  if (info?.canDirectPlay === true) return true
  if (info?.needsTranscode === true || info?.canDirectPlay === false) return false
  if (!path) return true
  const ext = extractVideoExtension(path).trim().toLowerCase().replace(/^\./, '')
  if (NON_NATIVE_EXTENSIONS.has(ext)) return false
  return BROWSER_NATIVE_EXTENSIONS.has(ext)
}

function isEditableEventTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false
  const tag = target.tagName
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return true
  if (target.isContentEditable) return true
  return Boolean(target.closest('[contenteditable="true"], [contenteditable=""]'))
}

function clampPanOffset(
  nextX: number,
  nextY: number,
  zoomLevel: ZoomLevel,
  viewportWidth: number,
  viewportHeight: number,
): { x: number; y: number } {
  if (zoomLevel <= 100 || viewportWidth <= 0 || viewportHeight <= 0) {
    return { x: 0, y: 0 }
  }
  const scale = zoomLevel / 100
  const maxX = ((scale - 1) * viewportWidth) / 2
  const maxY = ((scale - 1) * viewportHeight) / 2
  return {
    x: Math.min(maxX, Math.max(-maxX, nextX)),
    y: Math.min(maxY, Math.max(-maxY, nextY)),
  }
}

function waitWithAbort(ms: number, signal: AbortSignal): Promise<boolean> {
  if (signal.aborted) return Promise.resolve(false)
  return new Promise<boolean>((resolve) => {
    const onAbort = () => {
      window.clearTimeout(timer)
      resolve(false)
    }
    const timer = window.setTimeout(() => {
      signal.removeEventListener('abort', onAbort)
      resolve(!signal.aborted)
    }, ms)
    signal.addEventListener('abort', onAbort, { once: true })
  })
}

export function buildRenderCacheKey(input: {
  demosaic: {
    enabled: boolean
    modelId: string
    rescueMode: string
    sensitivity: string
    quantization: string
    strength: number
  }
  upscale: {
    enabled: boolean
    modelId: string
    family: string
    preset: string
    scaleFactor: number
  }
  blur: { enabled: boolean; backend: string }
  face: { enabled: boolean; backend: string }
  subtitle: { enabled: boolean; checkpoint: string; task: string }
  roiBox: [number, number, number, number] | null
  convertSettings: ConvertSettings | null
}): string {
  return JSON.stringify({
    demosaic: input.demosaic.enabled
      ? {
          enabled: true,
          modelId: input.demosaic.modelId,
          rescueMode: input.demosaic.rescueMode,
          sensitivity: input.demosaic.sensitivity,
          quantization: input.demosaic.quantization,
          strength: input.demosaic.strength,
        }
      : { enabled: false },
    upscale: input.upscale.enabled
      ? {
          enabled: true,
          modelId: input.upscale.modelId,
          family: input.upscale.family,
          preset: input.upscale.preset,
          scaleFactor: input.upscale.scaleFactor,
        }
      : { enabled: false },
    blur: input.blur.enabled ? { enabled: true, backend: input.blur.backend } : { enabled: false },
    face: input.face.enabled ? { enabled: true, backend: input.face.backend } : { enabled: false },
    subtitle: input.subtitle.enabled
      ? { enabled: true, checkpoint: input.subtitle.checkpoint, task: input.subtitle.task }
      : { enabled: false },
    roiBox: input.roiBox,
    convert_settings: input.convertSettings,
  })
}

export function manualSmudgeBoxFromPoint(
  xNorm: number,
  yNorm: number,
  frameWidth: number,
  frameHeight: number,
  boxFraction = 0.28,
): [number, number, number, number] {
  const safeW = Math.max(16, Math.round(frameWidth))
  const safeH = Math.max(16, Math.round(frameHeight))
  const cx = Math.max(0, Math.min(1, xNorm)) * safeW
  const cy = Math.max(0, Math.min(1, yNorm)) * safeH
  const halfW = Math.max(32, Math.round((safeW * boxFraction) / 2))
  const halfH = Math.max(32, Math.round((safeH * boxFraction) / 2))
  const x0 = Math.max(0, Math.min(safeW - 16, Math.round(cx - halfW)))
  const y0 = Math.max(0, Math.min(safeH - 16, Math.round(cy - halfH)))
  const x1 = Math.max(x0 + 16, Math.min(safeW, Math.round(cx + halfW)))
  const y1 = Math.max(y0 + 16, Math.min(safeH, Math.round(cy + halfH)))
  return [x0, y0, x1, y1]
}

export function normalizedRoiBoxFromHighlight(
  highlight: {
    box: [number, number, number, number] | null
    frameWidth: number
    frameHeight: number
  } | null,
): [number, number, number, number] | null {
  if (!highlight?.box) return null
  const { frameWidth, frameHeight } = highlight
  if (!Number.isFinite(frameWidth) || !Number.isFinite(frameHeight) || frameWidth <= 0 || frameHeight <= 0) {
    return null
  }
  const [rawX0, rawY0, rawX1, rawY1] = highlight.box
  if (![rawX0, rawY0, rawX1, rawY1].every((v) => typeof v === 'number' && Number.isFinite(v))) {
    return null
  }
  const x0 = Math.max(0, Math.min(1, rawX0 / frameWidth))
  const y0 = Math.max(0, Math.min(1, rawY0 / frameHeight))
  const x1 = Math.max(0, Math.min(1, rawX1 / frameWidth))
  const y1 = Math.max(0, Math.min(1, rawY1 / frameHeight))
  const w = x1 - x0
  const h = y1 - y0
  if (w <= 0 || h <= 0) return null
  return [
    Math.round(x0 * 10_000) / 10_000,
    Math.round(y0 * 10_000) / 10_000,
    Math.round(w * 10_000) / 10_000,
    Math.round(h * 10_000) / 10_000,
  ]
}

function timelineStatus(input: {
  probe: ProbeState
  frame: FrameState
  hasVisualStage: boolean
  renderedStale: boolean
  autoRender: boolean
  frameIndex: number
  playing: boolean
}): string {
  const { probe, frame, hasVisualStage, renderedStale, autoRender, frameIndex, playing } = input
  if (probe.status === 'offline') return probe.message ?? 'Core offline.'
  if (probe.status === 'loading') return 'Reading video metadata…'
  if (probe.status === 'error') return probe.message ?? 'Could not read video metadata.'
  if (probe.status === 'idle') return 'Select a video to preview.'
  if (playing) return 'Playing. The frame refreshes when playback pauses.'
  if (frame.status === 'loading') {
    return autoRender && hasVisualStage ? `Rendering frame ${frameIndex}…` : `Decoding frame ${frameIndex}…`
  }
  if (frame.status === 'error') return frame.message ?? 'Frame request failed.'
  if (!hasVisualStage) return 'Subtitles only: there is no visual stage to render. Scrub to check the decoded frame.'
  if (renderedStale) return 'Settings changed. Press Render Frame or enable auto-render.'
  if (frame.stagesApplied.includes('blur:no_localized_region') && frame.rendered) {
    return `No localized blur detected on frame ${frame.frameIndex ?? frameIndex} — rest kept untouched. Use Pick Blur on Screen to target a smudged spot.`
  }
  if (frame.rendered && frame.renderMs !== null) {
    return `Rendered frame ${frame.frameIndex ?? frameIndex} in ${Math.round(frame.renderMs)} ms.`
  }
  if (frame.original) return `Frame ${frameIndex} decoded.`
  return 'Ready.'
}

export function pipelineModeLabel(mode: UpscaleMode, scaleFactor: number): string {
  const upscale = `${formatScale(scaleFactor)}× Upscale`
  switch (mode) {
    case 'restore_only':
      return 'Standalone Demosaic'
    case 'upscale_only':
      return 'Standalone AI Upscale'
    case 'subtitle_only':
      return 'Standalone Subtitles'
    case 'restore_then_upscale':
      return `Demosaic + ${upscale}`
    case 'restore_only_and_subtitle':
      return 'Demosaic + Subtitles'
    case 'upscale_only_and_subtitle':
      return `${upscale} + Subtitles`
    case 'restore_then_upscale_and_subtitle':
      return `Demosaic + ${upscale} + Subtitles`
    case 'convert_only':
      return 'Convert & Compress'
    case 'convert_and_subtitle':
      return 'Convert & Compress + Subtitles'
  }
}

export function formatTimecode(frameIndex: number, fps: number): string {
  if (!Number.isFinite(frameIndex) || frameIndex < 0 || !Number.isFinite(fps) || fps <= 0) {
    return '--:--:--.---'
  }
  const totalMs = Math.round((frameIndex * 1000) / fps)
  const millis = totalMs % 1000
  const totalSeconds = Math.floor(totalMs / 1000)
  const seconds = totalSeconds % 60
  const minutes = Math.floor(totalSeconds / 60) % 60
  const hours = Math.floor(totalSeconds / 3600)
  return `${pad(hours, 2)}:${pad(minutes, 2)}:${pad(seconds, 2)}.${pad(millis, 3)}`
}

/** `HH:MM:SS.mmm · Frame X / Y`, where Y is the last frame index (frameCount - 1). */
export function formatFrameReadout(frameIndex: number, frameCount: number | null, fps: number): string {
  const timecode = formatTimecode(frameIndex, fps)
  const last = frameCount === null ? '—' : String(Math.max(0, frameCount - 1))
  return `${timecode} · Frame ${frameIndex} / ${last}`
}

export function clampFrame(frameIndex: number, maxFrame: number): number {
  if (!Number.isFinite(frameIndex)) return 0
  return Math.min(Math.max(0, Math.round(frameIndex)), Math.max(0, maxFrame))
}

export function clampSplitPercent(value: number): number {
  if (!Number.isFinite(value)) return 50
  return Math.min(SPLIT_MAX, Math.max(SPLIT_MIN, Math.round(value)))
}

export function playbackIntervalMs(fps: number): number {
  if (!Number.isFinite(fps) || fps <= 0) return 125
  return Math.max(100, Math.round(1000 / fps))
}

export function scaleFactorOf(scale: UpscaleSettings['scale']): number {
  return scale.kind === 'factor' ? scale.value : 2.0
}

function formatScale(value: number): string {
  return Number.isInteger(value) ? String(value) : value.toFixed(1)
}

function formatFps(fps: number): string {
  return `${Number(fps.toFixed(3))} fps`
}

function pad(value: number, width: number): string {
  return String(value).padStart(width, '0')
}

export interface FrameSampleBoxOverlay {
  artifactType: string
  label: string
  confidence: number
  box: [number, number, number, number]
  frameWidth: number
  frameHeight: number
  frameIndex: number
}

/**
 * Adds an identified blur/mosaic artifact type to `selected_artifact_types`.
 * Creates a focused selection (`[artifactType]`) when previously null/unset,
 * or appends without duplicates when a selection array already exists.
 */
export function selectIdentifiedArtifactType(
  currentSelected: string[] | null | undefined,
  artifactType: string,
): string[] {
  const trimmed = artifactType.trim()
  if (!trimmed) return currentSelected ? [...currentSelected] : []
  if (currentSelected === null || currentSelected === undefined) {
    return [trimmed]
  }
  if (currentSelected.includes(trimmed)) {
    return [...currentSelected]
  }
  return [...currentSelected, trimmed]
}

export function computeContainedMediaRect(
  containerWidth: number,
  containerHeight: number,
  mediaWidth: number,
  mediaHeight: number,
): { left: number; top: number; width: number; height: number } {
  if (
    !Number.isFinite(containerWidth)
    || !Number.isFinite(containerHeight)
    || containerWidth <= 0
    || containerHeight <= 0
  ) {
    return { left: 0, top: 0, width: 0, height: 0 }
  }
  if (
    !Number.isFinite(mediaWidth)
    || !Number.isFinite(mediaHeight)
    || mediaWidth <= 0
    || mediaHeight <= 0
  ) {
    return { left: 0, top: 0, width: containerWidth, height: containerHeight }
  }
  const containerAspect = containerWidth / containerHeight
  const mediaAspect = mediaWidth / mediaHeight
  if (mediaAspect > containerAspect) {
    const renderedWidth = containerWidth
    const renderedHeight = containerWidth / mediaAspect
    return {
      left: 0,
      top: (containerHeight - renderedHeight) / 2,
      width: renderedWidth,
      height: renderedHeight,
    }
  }
  const renderedHeight = containerHeight
  const renderedWidth = containerHeight * mediaAspect
  return {
    left: (containerWidth - renderedWidth) / 2,
    top: 0,
    width: renderedWidth,
    height: renderedHeight,
  }
}

export function computeNormalizedMediaPoint(
  clientX: number,
  clientY: number,
  containerRect: { left: number; top: number; width: number; height: number },
  mediaWidth: number,
  mediaHeight: number,
): { xNorm: number; yNorm: number } | null {
  if (containerRect.width <= 0 || containerRect.height <= 0) return null
  const contained = computeContainedMediaRect(
    containerRect.width,
    containerRect.height,
    mediaWidth,
    mediaHeight,
  )
  if (contained.width <= 0 || contained.height <= 0) return null
  const rawX = (clientX - (containerRect.left + contained.left)) / contained.width
  const rawY = (clientY - (containerRect.top + contained.top)) / contained.height
  const clamp01 = (v: number) => Math.min(1, Math.max(0, Number.isFinite(v) ? v : 0))
  return {
    xNorm: Number(clamp01(rawX).toFixed(6)),
    yNorm: Number(clamp01(rawY).toFixed(6)),
  }
}

export function computeBoxPercentRect(
  box: [number, number, number, number],
  frameWidth: number,
  frameHeight: number,
): { leftPct: number; topPct: number; widthPct: number; heightPct: number } | null {
  if (
    !Number.isFinite(frameWidth)
    || !Number.isFinite(frameHeight)
    || frameWidth <= 0
    || frameHeight <= 0
  ) {
    return null
  }
  const [x0, y0, x1, y1] = box
  const left = Math.min(Math.max(0, Math.min(x0, x1)), frameWidth)
  const top = Math.min(Math.max(0, Math.min(y0, y1)), frameHeight)
  const right = Math.min(Math.max(0, Math.max(x0, x1)), frameWidth)
  const bottom = Math.min(Math.max(0, Math.max(y0, y1)), frameHeight)
  const width = Math.max(0, right - left)
  const height = Math.max(0, bottom - top)
  if (width <= 0 || height <= 0) return null
  return {
    leftPct: (left / frameWidth) * 100,
    topPct: (top / frameHeight) * 100,
    widthPct: (width / frameWidth) * 100,
    heightPct: (height / frameHeight) * 100,
  }
}

export function formatIdentifiedArtifactLabel(
  label: string | null,
  artifactType: string | null,
  confidence: number | null,
): string {
  const base = label && label.trim().length > 0 ? label.trim() : (artifactType ?? 'Detected Blur')
  if (confidence !== null && Number.isFinite(confidence)) {
    return `${base} (${Math.round(confidence * 100)}%)`
  }
  return base
}

export function getSampleBoxesForFrame(
  report: ArtifactSampleReport | null,
  frameIndex: number,
): FrameSampleBoxOverlay[] {
  if (!report || !Array.isArray(report.detected_types)) return []
  const matches: FrameSampleBoxOverlay[] = []
  for (const detected of report.detected_types) {
    for (const sample of detected.sample_frames) {
      if (sample.frame_index === frameIndex) {
        matches.push({
          artifactType: detected.id,
          label: detected.label,
          confidence: sample.confidence,
          box: sample.box,
          frameWidth: report.width,
          frameHeight: report.height,
          frameIndex: sample.frame_index,
        })
      }
    }
  }
  return matches
}
