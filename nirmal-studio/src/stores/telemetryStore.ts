import type {
  LiveTelemetryState,
  ProblemDiagnosticItem,
  SpanHeatmapEntry,
} from '../contracts/opticalStudioContract.ts'
import type { BatchSummaryView } from '../components/upscale/types.ts'
import type { CanonicalJobState, GpuPreflightStatus, TelemetryFrame } from '../lib/telemetry_types.ts'
import { createTransientStore, useTransientSelector, type EqualityFn } from './stageStore.ts'

/** The shared live state plus the v2 queue's own inference flag, kept apart from the job-state projection. */
export type TelemetryStoreState = LiveTelemetryState & {
  /** True while a v2 batch item has active work. Set by the queue subscription in Studio. */
  batchInferring: boolean
}

export const INITIAL_TELEMETRY_STATE: TelemetryStoreState = {
  gpuPreflight: null,
  activeRung: null,
  vramTier: null,
  telemetryFrame: null,
  jobState: 'IDLE',
  isInferring: false,
  allowDiagnosticCpuFallback: false,
  problems: [],
  batchInferring: false,
}

export const telemetryStore = createTransientStore<TelemetryStoreState>(INITIAL_TELEMETRY_STATE)

export function useTelemetryStore<U = TelemetryStoreState>(
  selector: (state: TelemetryStoreState) => U = (s) => s as unknown as U,
  isEqual?: EqualityFn<U>,
): U {
  return useTransientSelector(telemetryStore, selector, isEqual)
}

const INFERRING_STATES: ReadonlySet<CanonicalJobState> = new Set<CanonicalJobState>([
  'PROBING', 'DETECTING', 'RECONSTRUCTING', 'UPSCALING', 'MUXING', 'STOPPING', 'CANCELLING',
])

const DERIVED_PREFIX = 'derived:'
const LOW_CONFIDENCE = 0.5
const LOW_VRAM_MB = 1536

export interface ProblemSources {
  gpuPreflight: GpuPreflightStatus | null
  jobState: CanonicalJobState
  spans?: readonly SpanHeatmapEntry[]
}

/** Plain-English diagnostics computed only from observed state; nothing is guessed. */
export function deriveProblems({ gpuPreflight, jobState, spans = [] }: ProblemSources): ProblemDiagnosticItem[] {
  const problems: ProblemDiagnosticItem[] = []
  const add = (
    id: string, severity: ProblemDiagnosticItem['severity'], stage: string,
    title: string, detail: string, remedy: string, frameIndex: number | null = null,
  ) => problems.push({ id: `${DERIVED_PREFIX}${id}`, severity, stage, title, detail, remedy, frameIndex })

  if (gpuPreflight) {
    if (gpuPreflight.diagnostic_cpu_active) {
      add('cpu-active', 'warning', 'preflight', 'Diagnostic CPU mode is active',
        gpuPreflight.degraded_reason ?? 'Inference is running without GPU acceleration.',
        'Turn off Allow Diagnostic CPU Fallback in Preferences once the NVIDIA driver is healthy.')
    } else if (!gpuPreflight.cuda_available) {
      add('cuda-missing', 'error', 'preflight', 'CUDA is not available',
        gpuPreflight.degraded_reason ?? 'No usable CUDA device was reported.',
        'Update the NVIDIA driver and repair the bundled CUDA runtime.')
    } else if (gpuPreflight.degraded_reason) {
      add('rung-degraded', 'warning', 'preflight', 'Running on a fallback acceleration rung',
        gpuPreflight.degraded_reason,
        'Jobs still run on the GPU. Install the TensorRT-RTX runtime for peak speed.')
    }
    if (gpuPreflight.vram_free_mb !== null && gpuPreflight.vram_free_mb < LOW_VRAM_MB) {
      add('vram-low', 'warning', 'preflight', 'Free VRAM is low',
        `${Math.round(gpuPreflight.vram_free_mb)} MB of video memory is free.`,
        'Close other GPU applications to avoid automatic tile step-down.')
    }
  }
  if (jobState === 'FAILED') {
    add('job-failed', 'error', 'job', 'A job failed', 'The last job ended in a failed state.',
      'Open the queue for the typed error, or the terminal log for the full trace.')
  }
  for (const span of spans) {
    if (!span.included || span.confidence >= LOW_CONFIDENCE || span.kind === 'manual') continue
    add(`span-${span.spanId}`, 'info', 'scan', 'Low-confidence span',
      `Frames ${span.startFrame}-${span.endFrame} scored ${Math.round(span.confidence * 100)}%.`,
      'Preview the span with Instant Frame, then exclude it or repaint it with the manual brush.',
      span.startFrame)
  }
  return problems
}

function mapItemState(state: string): CanonicalJobState | null {
  switch (state) {
    case 'queued': return 'QUEUED'
    case 'probing': return 'PROBING'
    case 'scanning': return 'DETECTING'
    case 'restoring':
    case 'verifying': return 'RECONSTRUCTING'
    case 'upscaling': return 'UPSCALING'
    case 'assembling':
    case 'output_verifying': return 'MUXING'
    case 'paused': return 'PAUSED'
    case 'stopping': return 'STOPPING'
    case 'cancelling': return 'CANCELLING'
    default: return null
  }
}

/** Projects the v2 queue onto the canonical job state (running work wins over waiting work). */
export function canonicalJobStateFromBatches(batches: readonly BatchSummaryView[]): CanonicalJobState {
  const states = batches.flatMap((batch) => batch.items.map((item) => item.state))
  const mapped = states.map(mapItemState).filter((state): state is CanonicalJobState => state !== null)
  const running = mapped.find((state) => INFERRING_STATES.has(state))
  if (running) return running
  if (mapped.includes('QUEUED')) return 'QUEUED'
  if (mapped.includes('PAUSED')) return 'PAUSED'
  if (states.includes('failed')) return 'FAILED'
  if (states.includes('completed')) return 'DONE'
  if (states.includes('cancelled')) return 'CANCELLED'
  return 'IDLE'
}

let previewInferring = false
/** Any one source of inference keeps the scene and the rendering cue active. */
const inferringFor = (jobState: CanonicalJobState, batchInferring: boolean): boolean =>
  batchInferring || previewInferring || INFERRING_STATES.has(jobState)

export const telemetryActions = {
  /** Reports the probe only. The CPU fallback flag is owned by `allowDiagnosticCpuFallback`, never by a probe. */
  setGpuPreflight(gpuPreflight: GpuPreflightStatus | null): void {
    telemetryStore.setState({
      gpuPreflight,
      activeRung: gpuPreflight?.active_rung ?? null,
      vramTier: gpuPreflight?.vram_tier ?? null,
    })
    telemetryActions.refreshProblems()
  },
  applyTelemetryFrame(telemetryFrame: TelemetryFrame): void {
    const { activeRung, vramTier } = telemetryStore.getState()
    telemetryStore.setState({
      telemetryFrame,
      activeRung: telemetryFrame.gpu_rung ?? activeRung,
      vramTier: telemetryFrame.vram_tier ?? vramTier,
    })
  },
  setJobState(jobState: CanonicalJobState): void {
    const changed = telemetryStore.getState().jobState !== jobState
    telemetryStore.setState({ jobState, isInferring: inferringFor(jobState, telemetryStore.getState().batchInferring) })
    if (changed) telemetryActions.refreshProblems()
  },
  /** Reports whether any v2 batch item is doing active work. Idempotent, so queue updates can call it freely. */
  setBatchInferring(active: boolean): void {
    const { batchInferring, jobState } = telemetryStore.getState()
    if (batchInferring === active) return
    telemetryStore.setState({ batchInferring: active, isInferring: inferringFor(jobState, active) })
  },
  /** Instant Frame work also counts as inference (it pauses the ambient scene). */
  setPreviewInferring(active: boolean): void {
    previewInferring = active
    const { jobState, batchInferring } = telemetryStore.getState()
    telemetryStore.setState({ isInferring: inferringFor(jobState, batchInferring) })
  },
  setDiagnosticCpuFallback(allowDiagnosticCpuFallback: boolean): void {
    telemetryStore.setState({ allowDiagnosticCpuFallback })
  },
  addProblem(problem: ProblemDiagnosticItem): void {
    const { problems } = telemetryStore.getState()
    telemetryStore.setState({ problems: [...problems.filter((entry) => entry.id !== problem.id), problem] })
  },
  dismissProblem(id: string): void {
    const { problems } = telemetryStore.getState()
    if (!problems.some((entry) => entry.id === id)) return
    telemetryStore.setState({ problems: problems.filter((entry) => entry.id !== id) })
  },
  /** Replaces derived diagnostics and keeps the ones reported explicitly via `addProblem`. */
  refreshProblems(spans?: readonly SpanHeatmapEntry[]): void {
    const { problems, gpuPreflight, jobState } = telemetryStore.getState()
    const reported = problems.filter((entry) => !entry.id.startsWith(DERIVED_PREFIX))
    const derived = deriveProblems({ gpuPreflight, jobState, ...(spans ? { spans } : {}) })
    if (reported.length + derived.length === 0 && problems.length === 0) return
    telemetryStore.setState({ problems: [...reported, ...derived] })
  },
  reset(): void {
    previewInferring = false
    telemetryStore.setState(INITIAL_TELEMETRY_STATE)
  },
}
