import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ChangeEvent,
  type DragEvent,
  type FormEvent,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
} from 'react'
import { convertFileSrc, isTauri } from '@tauri-apps/api/core'
import type { CoreConnection } from '../lib/coreClient'
import type { RestorationSettingsSubset } from '../lib/upscaleApiV2'
import {
  PRESET_FAMILY_MAP,
  SPLICE_MODES,
  createDefaultConvertSettings,
  type ConvertSettings,
  type DraftSourceItem,
  type OutputSettings,
  type SpliceMode,
  type SubtitleWorkflowSettings,
  type UpscaleMode,
  type UpscaleSettings,
} from './upscale/types'
import { extractBaseName, extractVideoExtension } from './MediaDropzone'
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
  probeVideoPreview,
  renderPreviewFrame,
  type PreviewConvertEstimate,
  type PreviewDemosaicParams,
  type PreviewUpscaleParams,
  type PreviewVideoInfo,
} from '../lib/previewClient'
import { ConvertStageCard, formatBytes } from './ConvertStageCard'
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
const SPLIT_MIN = 5
const SPLIT_MAX = 95
const ZOOM_LEVELS = [100, 200, 400] as const
type ZoomLevel = (typeof ZOOM_LEVELS)[number]
type ViewMode = 'split' | 'side' | 'original' | 'rendered'
const VIEW_MODES: readonly { id: ViewMode; label: string }[] = [
  { id: 'split', label: 'Split' },
  { id: 'side', label: 'Side-by-Side' },
  { id: 'original', label: 'Original' },
  { id: 'rendered', label: 'Rendered' },
]
const VIDEO_ACCEPT = 'video/*,.mkv,.mp4,.mov,.avi,.ts,.m2ts,.mts,.webm,.wmv,.flv,.m4v'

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
  convertEstimate: PreviewConvertEstimate | null
  /** Render settings key the rendered frame was produced with, used to flag stale renders. */
  renderedKey: string | null
  message: string | null
}

interface NativeMeta {
  path: string
  width: number
  height: number
}

const IDLE_PROBE: ProbeState = { status: 'idle', info: null, message: null }
const EMPTY_FRAME: FrameState = {
  status: 'idle',
  frameIndex: null,
  original: null,
  rendered: null,
  renderMs: null,
  activeModelId: null,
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
  const [autoRender, setAutoRender] = useState(true)
  const [splitPercent, setSplitPercent] = useState(50)
  const [viewMode, setViewMode] = useState<ViewMode>('split')
  const [zoom, setZoom] = useState<ZoomLevel>(100)
  const frameSeqRef = useRef(0)
  const frameAbortRef = useRef<AbortController | null>(null)
  const wipeDraggingRef = useRef(false)
  const wipePercentRef = useRef(50)
  const wipeOverlayRef = useRef<HTMLDivElement | null>(null)
  const wipeHandleRef = useRef<HTMLDivElement | null>(null)

  const [customProfiles, setCustomProfiles] = useState<StudioProfile[]>([])
  const [saveOpen, setSaveOpen] = useState(false)
  const [saveName, setSaveName] = useState('')
  const [saveError, setSaveError] = useState<string | null>(null)
  const [ltxAckLocal, setLtxAckLocal] = useState(false)
  const [localPerformanceMode, setLocalPerformanceMode] = useState<PerformanceMode>('balanced')
  const [identityAnchorMode, setIdentityAnchorMode] = useState<IdentityAnchorMode>(() =>
    restorationSettings.reference_face_path ? 'custom_reference' : 'auto_closeups',
  )
  const [referenceFacePreviewUrl, setReferenceFacePreviewUrl] = useState<string | null>(null)
  const refFaceInputRef = useRef<HTMLInputElement | null>(null)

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

  useEffect(() => () => frameAbortRef.current?.abort(), [])

  useEffect(() => {
    return () => {
      if (browserUrl) URL.revokeObjectURL(browserUrl)
    }
  }, [browserUrl])

  const [localConvertSettings, setLocalConvertSettings] = useState<ConvertSettings>(createDefaultConvertSettings)
  const convertSettings = convertSettingsProp ?? localConvertSettings
  const handleConvertSettingsChange = (next: ConvertSettings) => {
    setLocalConvertSettings(next)
    onConvertSettingsChange?.(next)
  }
  const primarySource = sources.find((item) => item.kind === 'file') ?? null
  const primaryPath = primarySource?.path ?? null
  const stages = useMemo(() => togglesFromMode(mode), [mode])
  const convertActive = Boolean(convertEnabledProp ?? stages.convert ?? (mode === 'convert_only' || mode === 'convert_and_subtitle'))
  const convertOnlyVisual = convertActive && !stages.demosaic && !stages.upscale
  const hasVisualStage = stages.demosaic || stages.upscale || convertOnlyVisual
  const info = probe.status === 'ready' ? probe.info : null
  const coreReady = connection.connected && info !== null
  const maxFrame = info ? Math.max(0, info.frameCount - 1) : 0
  const scaleFactor = scaleFactorOf(upscaleSettings.scale)
  const pipelineLabel = useMemo(() => pipelineModeLabel(mode, scaleFactor), [mode, scaleFactor])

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
  // Only settings that actually affect instant frame preview invalidate the render cache.
  const renderKey = useMemo(() => JSON.stringify({
    demosaic: {
      enabled: stages.demosaic,
      modelId: stages.demosaic ? restorationSettings.model_id : null,
    },
    upscale: {
      enabled: stages.upscale,
      modelId: stages.upscale ? upscaleSettings.model_id : null,
      scaleFactor: stages.upscale ? scaleFactor : null,
    },
    convert: convertOnlyVisual ? convertSettings : null,
  }), [stages.demosaic, restorationSettings.model_id, stages.upscale, upscaleSettings.model_id, scaleFactor, convertOnlyVisual, convertSettings])
  const renderedStale = frame.rendered !== null && frame.renderedKey !== renderKey

  // Probe the primary file whenever the core connection or the source path changes.
  useEffect(() => {
    frameAbortRef.current?.abort()
    frameSeqRef.current += 1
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
  }, [connection, primaryPath])

  // Pausing (or a settings or frame change while paused) requests the frame. Auto-render
  // debounces longer so scrubbing renders only the frame the user settles on.
  const requestFrame = async (render: boolean) => {
    if (!primaryPath || !coreReady) return
    const seq = frameSeqRef.current + 1
    frameSeqRef.current = seq
    frameAbortRef.current?.abort()
    const controller = new AbortController()
    frameAbortRef.current = controller
    setFrame((previous) => ({ ...previous, status: 'loading', message: null }))
    const result = await renderPreviewFrame(
      connection,
      {
        path: primaryPath,
        frameIndex,
        render: render && hasVisualStage,
        demosaic: demosaicParams,
        upscale: upscaleParams,
        ...(convertOnlyVisual ? { convert_settings: convertSettings } : {}),
      },
      { signal: controller.signal },
    )
    if (seq !== frameSeqRef.current) return
    if (result.ok) {
      setFrame({
        status: 'ready',
        frameIndex: result.value.frameIndex,
        original: result.value.originalDataUrl,
        rendered: result.value.renderedDataUrl,
        renderMs: result.value.renderMs,
        activeModelId: result.value.activeModelId,
        convertEstimate: result.value.convert_estimate ?? null,
        renderedKey: result.value.renderedDataUrl ? renderKey : null,
        message: null,
      })
      return
    }
    if (result.code === 'cancelled') return
    setFrame((previous) => ({ ...previous, status: 'error', message: result.message }))
  }

  useEffect(() => {
    if (!primaryPath || !coreReady || playing) return
    const timer = window.setTimeout(
      () => {
        void requestFrame(autoRender)
      },
      autoRender ? AUTO_RENDER_DEBOUNCE_MS : ORIGINAL_DEBOUNCE_MS,
    )
    return () => window.clearTimeout(timer)
    // requestFrame reads the latest render values; every input it depends on is listed here.
  }, [primaryPath, coreReady, playing, autoRender, frameIndex, renderKey, hasVisualStage, connection])

  useEffect(() => {
    if (!playing || !info) return
    const intervalId = window.setInterval(() => {
      setFrameIndex((previous) => Math.min(previous + 1, maxFrame))
    }, playbackIntervalMs(info.fps))
    return () => window.clearInterval(intervalId)
  }, [playing, info, maxFrame])

  useEffect(() => {
    if (playing && info && frameIndex >= maxFrame) setPlaying(false)
  }, [playing, info, frameIndex, maxFrame])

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

  const stepFrame = (delta: number) => {
    setPlaying(false)
    setFrameIndex((previous) => clampFrame(previous + delta, maxFrame))
  }

  const togglePlayback = () => {
    if (!info) return
    if (!playing && frameIndex >= maxFrame) setFrameIndex(0)
    setPlaying((previous) => !previous)
  }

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
  const isLtxSelected = restorationSettings.model_id === 'kiyo-ltx-v1.2'
  const ltxAcknowledged = restorationExt.non_commercial_accepted ?? ltxAckLocal
  const activePerformanceMode: PerformanceMode = performanceModeProp ?? localPerformanceMode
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

  const nativeSource = primaryPath ? (desktopShell ? convertFileSrc(primaryPath) : browserUrl) : null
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
  const showRenderedFrame = coreReady && frame.original !== null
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

  const restorationOption = ensureOption(RESTORATION_MODEL_OPTIONS, restorationSettings.model_id)
  const upscaleModelOption = ensureOption(UPSCALE_MODEL_OPTIONS, upscaleSettings.model_id)
  const whisperModelOption = ensureOption(WHISPER_MODEL_OPTIONS, subtitleWorkflow.checkpoint)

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

  return (
    <div
      className="pro-studio-workspace"
      data-active-scan-job-id={activeScanJobId ?? undefined}
      data-legacy-render-label="⚡ Render Frame"
    >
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
              accept={VIDEO_ACCEPT}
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
                <span className="pro-source-name" title={primaryPath ?? undefined}>
                  {extractBaseName(primaryPath ?? '') || primaryPath}
                </span>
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
              </div>
              <div className="pro-view-switch" role="group" aria-label="View mode">
                {VIEW_MODES.map((option) => (
                  <button
                    key={option.id}
                    type="button"
                    className="pro-segment-btn"
                    aria-pressed={viewMode === option.id}
                    disabled={option.id === 'rendered' && frame.rendered === null}
                    onClick={() => setViewMode(option.id)}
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

            <div className="pro-monitor-stage">
              {showRenderedFrame && frame.original ? (
                <div className="pro-frame-viewport">
                  <div className="pro-frame-zoom" style={{ transform: `scale(${zoom / 100})` }}>
                    {viewMode === 'split' && frame.rendered ? (
                      <div
                        className="pro-wipe"
                        onPointerDown={(event) => handleWipePointer(event, 'down')}
                        onPointerMove={(event) => handleWipePointer(event, 'move')}
                        onPointerUp={finishWipeDrag}
                        onPointerCancel={finishWipeDrag}
                      >
                        <img className="pro-wipe-base" src={frame.rendered} alt="Rendered frame" draggable={false} />
                        <div
                          ref={wipeOverlayRef}
                          className="pro-wipe-overlay"
                          style={{ clipPath: `inset(0 ${100 - splitPercent}% 0 0)` }}
                        >
                          <img src={frame.original} alt="Original decoded frame" draggable={false} />
                        </div>
                        <div ref={wipeHandleRef} className="pro-wipe-handle" style={{ left: `${splitPercent}%` }} aria-hidden="true" />
                      </div>
                    ) : viewMode === 'side' ? (
                      <div className="pro-side-by-side">
                        <figure>
                          <img src={frame.original} alt="Original decoded frame" draggable={false} />
                          <figcaption>Original</figcaption>
                        </figure>
                        <figure>
                          {frame.rendered ? (
                            <img src={frame.rendered} alt="Rendered frame" draggable={false} />
                          ) : (
                            <div className="pro-render-placeholder">Render to compare</div>
                          )}
                          <figcaption>Rendered</figcaption>
                        </figure>
                      </div>
                    ) : viewMode === 'rendered' && frame.rendered ? (
                      <img src={frame.rendered} alt="Rendered frame" draggable={false} />
                    ) : (
                      <img src={frame.original} alt="Original decoded frame" draggable={false} />
                    )}
                  </div>
                </div>
              ) : (
                <video
                  key={primaryPath ?? 'none'}
                  className="pro-native-video"
                  src={nativeSource ?? undefined}
                  controls
                  preload="metadata"
                  onLoadedMetadata={(event) => {
                    if (primaryPath) {
                      setNativeMeta({
                        path: primaryPath,
                        width: event.currentTarget.videoWidth,
                        height: event.currentTarget.videoHeight,
                      })
                    }
                  }}
                />
              )}
              {viewMode === 'split' && frame.rendered && showRenderedFrame && (
                <input
                  type="range"
                  className="pro-wipe-slider"
                  min={SPLIT_MIN}
                  max={SPLIT_MAX}
                  value={splitPercent}
                  onChange={(event) => {
                    const nextPercent = clampSplitPercent(Number(event.currentTarget.value))
                    wipePercentRef.current = nextPercent
                    setSplitPercent(nextPercent)
                  }}
                  aria-label="Before and after split position"
                />
              )}
            </div>

            {sourceStrip}

            <div className="pro-timeline-bar">
              <div className="pro-timeline-transport">
                <button type="button" className="pro-icon-btn" onClick={() => stepFrame(-1)} disabled={!info} aria-label="Step back one frame">
                  -1f
                </button>
                <button type="button" className="pro-btn-tonal" onClick={togglePlayback} disabled={!info}>
                  <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false">
                    {playing ? <path d="M9 6v12M15 6v12" /> : <path d="m8 5 11 7-11 7z" />}
                  </svg>
                  {playing ? 'Pause' : 'Play'}
                </button>
                <button type="button" className="pro-icon-btn" onClick={() => stepFrame(1)} disabled={!info} aria-label="Step forward one frame">
                  +1f
                </button>
                <span className="pro-timecode">{formatFrameReadout(frameIndex, info?.frameCount ?? null, info?.fps ?? 0)}</span>
              </div>
              <input
                type="range"
                className="pro-frame-scrubber"
                min={0}
                max={maxFrame}
                value={info ? frameIndex : 0}
                disabled={!info}
                onChange={(event) => {
                  setPlaying(false)
                  setFrameIndex(clampFrame(Number(event.currentTarget.value), maxFrame))
                }}
                aria-label="Frame scrubber"
              />
              <div className="pro-render-controls">
                <button
                  type="button"
                  className="pro-btn-primary pro-render-btn"
                  onClick={() => void requestFrame(true)}
                  disabled={renderDisabled}
                >
                  <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false">
                    <rect x="4" y="4" width="16" height="16" rx="2" />
                    <path d="M8 15l3-3 2 2 3-4 2 5H8z" />
                  </svg>
                  Render Frame
                </button>
                <label className="pro-auto-render">
                  <input type="checkbox" checked={autoRender} onChange={(event) => setAutoRender(event.currentTarget.checked)} />
                  Auto-render on scrub
                </label>
                <p className={`pro-timeline-note${frame.status === 'error' ? ' pro-timeline-note-error' : ''}`} role="status">
                  {timelineNote}
                </p>
              </div>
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
                    setFrameIndex(clampFrame(targetFrame, maxFrame))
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
