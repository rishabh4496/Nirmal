/**
 * Plain-English diagnostics for the Problem Finder. Every item is derived from real store
 * state or from notices the stage itself observed; nothing is synthesised.
 */
import { createTransientStore } from '../stores/stageStore.ts'
import { telemetryStore, themeStore } from '../stores/index.ts'
import type {
  LiveTelemetryState,
  ProblemDiagnosticItem,
  QueueWorkspaceState,
  SpanHeatmapEntry,
} from '../contracts/opticalStudioContract.ts'
import { requestInstantFrame } from './transport.ts'

export const LOW_CONFIDENCE = 0.6

/** Shown while a browser-picked file has not reached the core, so live GPU rendering is unavailable. */
export const BROWSER_PREVIEW_HINT =
  'Browser preview: start nirmal-core to enable live GPU Instant Frame rendering on local files'

export interface StageNotices {
  /** Last Instant Frame failure for the active media, if any. */
  previewError: { code: string; message: string } | null
  /** Set when the core could not direct-play the file and built or streamed a proxy. */
  transcodeNotice: string | null
  mediaError: string | null
  /** Plain-language reason Instant Frame is idle for the active media. Not an error. */
  previewHint?: string | null
}

export const stageNoticeStore = createTransientStore<StageNotices>({
  previewError: null,
  transcodeNotice: null,
  mediaError: null,
  previewHint: null,
})

export interface Diagnostic extends ProblemDiagnosticItem {
  run?: () => void
}

/**
 * Only explicit memory failures and tile step-downs count. A bare "tile" or "step down" also
 * matches unrelated text (a tiled layout, a step-down converter), so those words alone do not.
 */
const OOM_PATTERN = /out of memory|\boom\b|\btile[- ]size\b|\btiles? (?:were |was )?(?:stepped|step)[- ]?down\b/i
const MODEL_ERRORS = new Set(['model_weights_missing', 'model_not_ready', 'non_commercial_acceptance_required'])

const openModelHub = () => themeStore.setState({ modelHubOpen: true })

export function collectDiagnostics(
  telemetry: LiveTelemetryState,
  spans: SpanHeatmapEntry[],
  notices: StageNotices,
  batches: QueueWorkspaceState['batches'],
): Diagnostic[] {
  const items: Diagnostic[] = telemetry.problems.map((p) => ({ ...p }))
  const add = (item: Diagnostic) => items.push(item)
  const gpu = telemetry.gpuPreflight

  if (gpu?.diagnostic_cpu_active || telemetry.activeRung === 'RUNG_4_DIAGNOSTIC_CPU') {
    add({
      id: 'gpu-cpu-rung', severity: 'warning', stage: 'runtime',
      title: 'Rung 4 diagnostic CPU mode is active',
      detail: 'Processing is running on the CPU and will be very slow.',
      remedy: 'Check the NVIDIA driver, then turn off diagnostic CPU fallback.',
      ...(telemetry.allowDiagnosticCpuFallback
        ? {
            actionLabel: 'Turn off CPU fallback',
            run: () => telemetryStore.setState({ allowDiagnosticCpuFallback: false }),
          }
        : {}),
    })
  }
  if (gpu && !gpu.cuda_available) {
    add({
      id: 'gpu-no-cuda', severity: 'error', stage: 'runtime', title: 'CUDA is not available',
      detail: gpu.degraded_reason ?? 'The core did not find a usable CUDA device.',
      remedy: 'Update the NVIDIA driver and restart Nirmal Studio.',
    })
  } else if (gpu?.degraded_reason) {
    const oom = OOM_PATTERN.test(gpu.degraded_reason)
    add({
      id: 'gpu-degraded', severity: 'warning', stage: 'runtime',
      title: oom ? 'Tile size was stepped down to fit VRAM' : 'GPU acceleration is degraded',
      detail: gpu.degraded_reason,
      remedy: oom
        ? 'Close other GPU applications to return to larger tiles. Output stays on the GPU.'
        : 'Processing continues on a slower GPU rung. Review the terminal for the failing component.',
    })
  }
  if (gpu && gpu.cuda_available && !gpu.pynv_codec_available) {
    add({
      id: 'gpu-pynv', severity: 'info', stage: 'decode', title: 'Zero-copy hardware decode is unavailable',
      detail: 'PyNvVideoCodec is not active, so FFmpeg handles decoding.',
      remedy: 'No action is required. Install the codec package for faster decode.',
    })
  }
  const frame = telemetry.telemetryFrame
  if (frame?.vram_used_mb != null && frame.vram_total_mb && frame.vram_used_mb / frame.vram_total_mb > 0.94) {
    add({
      id: 'vram-high', severity: 'warning', stage: frame.stage_name ?? 'processing', title: 'VRAM is nearly full',
      detail: `${Math.round(frame.vram_used_mb)} of ${Math.round(frame.vram_total_mb)} MB in use. The engine may step tile size down.`,
      remedy: 'Close other GPU applications or lower the output scale.',
    })
  }
  if (notices.previewError) {
    const { code, message } = notices.previewError
    const model = MODEL_ERRORS.has(code)
    add({
      id: `preview-${code}`, severity: 'error', stage: 'preview',
      title: model ? 'A model checkpoint is missing or not accepted' : 'Instant Frame failed',
      detail: message,
      remedy: model
        ? 'Download or verify the model, and accept its license, in Model Hub.'
        : 'Retry the frame. If it fails again, check the terminal.',
      actionLabel: model ? 'Open Model Hub' : 'Retry frame',
      run: model ? openModelHub : requestInstantFrame,
    })
  }
  if (notices.transcodeNotice) {
    add({
      id: 'codec-transcode', severity: 'info', stage: 'probe', title: 'Playback uses a transcoded proxy',
      detail: notices.transcodeNotice,
      remedy: 'No action is required. Export still reads the original file.',
    })
  }
  if (notices.mediaError) {
    add({
      id: 'media-error', severity: 'warning', stage: 'probe', title: 'The source could not be displayed',
      detail: notices.mediaError,
      remedy: 'Reconnect the desktop core or choose the file again.',
    })
  }
  for (const batch of batches) {
    batch.items.forEach((item, index) => {
      if (!item.error) return
      add({
        id: `batch-${batch.batch_id}-${index}`, severity: 'error', stage: item.stage ?? 'queue',
        title: `Queue item failed: ${item.input.split(/[\\/]/).pop()}`,
        detail: item.error.message,
        remedy: 'Open the queue drawer to review and retry this item.',
      })
    })
  }
  for (const span of spans) {
    // An excluded span is a decision the user already made, not a problem to review.
    if (!span.included) continue
    if (!span.reviewBadge && span.confidence >= LOW_CONFIDENCE) continue
    add({
      id: `span-${span.spanId}`, severity: 'warning', stage: 'verify', frameIndex: span.startFrame,
      title: span.reviewBadge ? `Span flagged: ${span.reviewBadge}` : 'Low-confidence detection',
      detail: `Frames ${span.startFrame}–${span.endFrame}, confidence ${Math.round(span.confidence * 100)}%.`,
      remedy: 'Inspect the span and exclude it if the detection is wrong.',
      actionLabel: 'Jump to Frame',
    })
  }
  return items
}
