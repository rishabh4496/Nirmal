/**
 * Pure NIR-015 subtitle workflow contract, payload builders, policy labels,
 * and fail-closed readiness gates shared by Studio UI and unit tests.
 *
 * Truthfulness rules:
 * - Never mark subtitle generation, language detection, existing-subtitle
 *   inspection, or processing workers ready without an explicit backend probe.
 * - Never emit unaccepted wire keys inside `request.subtitle`; NIR-014 defines
 *   `SubtitleSettings` with `extra="forbid"` containing only `checkpoint` and `device`.
 * - `restore_only_and_subtitle` and `upscale_only_and_subtitle` exist in later
 *   NIR-014/NIR-015 backend drafts (`50e0e06` / `5df8b76`), but remain gated and
 *   blocked in this build until the connected backend API v2 exposes readiness
 *   and executor support for them.
 */

import type { CapabilitiesV2Response, ModelDescriptorV2 } from '../../lib/upscaleApiV2.ts';
import type {
  BackendAvailability,
  OutputContainer,
  OutputSettings,
  PreflightCheck,
  SubtitleCheckpoint,
  SubtitleDevice,
  SubtitleMode,
  SubtitleSettings,
  SubtitleWorkflowSettings,
  UpscaleMode,
  UpscaleSettings,
} from './types.ts';

export const SUBTITLE_MODES: readonly SubtitleMode[] = [
  'subtitle_only',
  'restore_only_and_subtitle',
  'upscale_only_and_subtitle',
  'restore_then_upscale_and_subtitle',
] as const;

/**
 * Subtitle modes in the earlier NIR-014 API v2 baseline (`models_v2.py` at 2a33999).
 * Later backend drafts (`50e0e06` / `5df8b76`) also define `restore_only_and_subtitle`
 * and `upscale_only_and_subtitle`, which stay gated here until connected API readiness
 * and executor support exist.
 */
export const NIR014_CONTRACT_SUBTITLE_MODES: readonly SubtitleMode[] = [
  'subtitle_only',
  'restore_then_upscale_and_subtitle',
] as const;

/** Pinned checkpoint supported by backend NIR-013 (`engine.py`) and NIR-014 (`models_v2.py`). */
export const NIR013_PINNED_CHECKPOINT = 'faster-whisper-small' as const;

export const MODE_LABELS: Record<UpscaleMode, string> = {
  upscale_only: 'Standalone upscaling',
  restore_only: 'Restore + demosaic only',
  restore_then_upscale: 'Restore + upscale',
  subtitle_only: 'Subtitles only',
  restore_only_and_subtitle: 'Restore + demosaic + subtitles',
  upscale_only_and_subtitle: 'Upscale + subtitles',
  restore_then_upscale_and_subtitle: 'Restore + upscale + subtitles',
};

export const SUBTITLE_WORKFLOW_POLICIES = {
  sourceLanguage: {
    label: 'Source language',
    status: 'Auto-detect (requested)',
    detail: 'Not detected yet. Auto-detection runs only inside the local backend subtitle engine.',
  },
  outputLanguage: {
    label: 'Subtitle output',
    status: 'English (en)',
    detail: 'English speech is transcribed and non-English speech is translated to English SRT by the backend engine.',
  },
  existingSubtitles: {
    label: 'Existing subtitle streams',
    skipStatus: 'Skip if subtitles exist',
    noSkipStatus: 'Regenerate requested (unsupported)',
    skipDetail: 'Inputs with embedded subtitle streams are skipped/preserved by the backend; local drafts are not probed yet.',
    noSkipDetail: 'The current backend always skips/preserves existing subtitle streams and has no override flag.',
  },
} as const;

export type HealthProbe =
  | { kind: 'pending' }
  | { kind: 'valid'; coreVersion: string; processingWorkersReady: boolean }
  | { kind: 'route-missing' }
  | { kind: 'invalid'; message: string }
  | { kind: 'unavailable'; message: string };

export type ModelsProbe =
  | { kind: 'pending' }
  | { kind: 'loaded'; models: ModelDescriptorV2[] }
  | { kind: 'failed'; message: string };

export const UNSUPPORTED_RESTORE_UPSCALE_MODES: readonly UpscaleMode[] = [
  'restore_then_upscale',
  'restore_then_upscale_and_subtitle',
] as const;

export type CapabilitiesProbe =
  | { state: 'pending' }
  | { state: 'loaded'; value: CapabilitiesV2Response }
  | { state: 'failed'; message: string };

export interface ApiV2Readiness {
  ready: boolean;
  connectionLabel: string;
  summary: string;
  checks: PreflightCheck[];
  backendAvailability: BackendAvailability;
}

export interface BatchQueueModeSummary {
  mode: UpscaleMode;
  modeLabel: string;
  includesSubtitles: boolean;
  includesRestoration: boolean;
  includesUpscale: boolean;
  sourceLanguage: 'auto' | null;
  outputLanguage: 'en' | null;
  skipIfSubtitlesExist: boolean | null;
  outputContainer: OutputContainer;
  containerBehavior: string;
}

export interface ModeRequestDraft {
  mode: UpscaleMode;
  profile_id: null;
  restoration_settings: null;
  upscale: UpscaleSettings | null;
  subtitle: SubtitleSettings | null;
  output: OutputSettings;
  queueSettings: BatchQueueModeSummary;
}

export const SUBTITLE_CHECKPOINTS: readonly SubtitleCheckpoint[] = [NIR013_PINNED_CHECKPOINT] as const;
const SUBTITLE_DEVICES: readonly SubtitleDevice[] = ['auto', 'cuda', 'cpu'];

export function isSubtitleMode(mode: UpscaleMode): mode is SubtitleMode {
  return (SUBTITLE_MODES as readonly string[]).includes(mode);
}

export function isNir014ContractSubtitleMode(mode: UpscaleMode): boolean {
  return (NIR014_CONTRACT_SUBTITLE_MODES as readonly string[]).includes(mode);
}

export function isUnsupportedRestoreUpscaleMode(mode: UpscaleMode): boolean {
  return (UNSUPPORTED_RESTORE_UPSCALE_MODES as readonly string[]).includes(mode);
}

export function modeNeedsRestoration(mode: UpscaleMode): boolean {
  return mode === 'restore_only'
    || mode === 'restore_then_upscale'
    || mode === 'restore_only_and_subtitle'
    || mode === 'restore_then_upscale_and_subtitle';
}

export function modeNeedsUpscale(mode: UpscaleMode): boolean {
  return mode === 'upscale_only'
    || mode === 'restore_then_upscale'
    || mode === 'upscale_only_and_subtitle'
    || mode === 'restore_then_upscale_and_subtitle';
}

export function isValidSubtitleCheckpoint(value: unknown): value is SubtitleCheckpoint {
  return typeof value === 'string' && (SUBTITLE_CHECKPOINTS as readonly string[]).includes(value);
}

export function isValidSubtitleDevice(value: unknown): value is SubtitleDevice {
  return typeof value === 'string' && (SUBTITLE_DEVICES as readonly string[]).includes(value);
}

/** Extract only the wire fields accepted by NIR-014 `SubtitleSettings`. */
export function toSubtitleWireSettings(settings: SubtitleWorkflowSettings): SubtitleSettings {
  return {
    checkpoint: settings.checkpoint,
    device: settings.device,
  };
}

export function describeSubtitleContainerBehavior(container: OutputContainer): string {
  switch (container) {
    case 'auto':
      return 'Auto: prefers MP4 (mov_text only), then falls back to MKV (subrip, ass, webvtt); fails closed if existing subtitle codecs fit neither.';
    case 'mp4':
      return 'MP4: mov_text only (converts generated English SRT to mov_text); explicit incompatible containers fail closed.';
    case 'mkv':
      return 'MKV: subrip, ass, and webvtt only (stream-copies media and appends generated English SRT); explicit incompatible containers fail closed.';
  }
}

export function describeWorkflowTemplate(template: {
  mode: UpscaleMode;
  upscale: UpscaleSettings;
  subtitle: SubtitleWorkflowSettings;
  output: OutputSettings;
}): string {
  const container = template.output.container.toUpperCase();
  const codec = template.output.codec.toUpperCase();
  const skip = template.subtitle.skip_if_subtitles_exist ? 'skip existing' : 'no-skip (unsupported)';
  const subtitleDetail = `auto→en · ${skip} · ${template.subtitle.checkpoint} · ${template.subtitle.device}`;

  if (template.mode === 'subtitle_only') {
    return `subtitle only · ${subtitleDetail} · ${container}`;
  }

  const parts = [template.mode.replaceAll('_', ' ')];
  if (modeNeedsUpscale(template.mode)) {
    const scale = template.upscale.scale.kind === 'factor'
      ? `${template.upscale.scale.value}×`
      : `${template.upscale.scale.width}×${template.upscale.scale.height}`;
    parts.push(template.upscale.quality_preset, scale);
  }
  if (isSubtitleMode(template.mode)) {
    parts.push(`subtitles ${subtitleDetail}`);
  }
  parts.push(`${container} / ${codec}`);
  return parts.join(' · ');
}

export function buildBatchQueueModeSummary(
  mode: UpscaleMode,
  subtitleWorkflow: SubtitleWorkflowSettings,
  outputContainer: OutputContainer,
): BatchQueueModeSummary {
  const includesSubtitles = isSubtitleMode(mode);
  return {
    mode,
    modeLabel: MODE_LABELS[mode],
    includesSubtitles,
    includesRestoration: modeNeedsRestoration(mode),
    includesUpscale: modeNeedsUpscale(mode),
    sourceLanguage: includesSubtitles ? subtitleWorkflow.source_language : null,
    outputLanguage: includesSubtitles ? subtitleWorkflow.output_language : null,
    skipIfSubtitlesExist: includesSubtitles ? subtitleWorkflow.skip_if_subtitles_exist : null,
    outputContainer,
    containerBehavior: describeSubtitleContainerBehavior(outputContainer),
  };
}

export function buildModeRequestDraft(params: {
  mode: UpscaleMode;
  upscale: UpscaleSettings;
  subtitleWorkflow: SubtitleWorkflowSettings;
  output: OutputSettings;
}): ModeRequestDraft {
  const { mode, upscale, subtitleWorkflow, output } = params;
  return {
    mode,
    profile_id: null,
    restoration_settings: null,
    upscale: modeNeedsUpscale(mode) ? upscale : null,
    subtitle: isSubtitleMode(mode) ? toSubtitleWireSettings(subtitleWorkflow) : null,
    output,
    queueSettings: buildBatchQueueModeSummary(mode, subtitleWorkflow, output.container),
  };
}

export function restorationSettingsCheck(mode: UpscaleMode): PreflightCheck | null {
  if (!modeNeedsRestoration(mode)) return null;
  return {
    id: 'restoration-settings',
    label: 'Restoration settings',
    status: 'blocked',
    detail: `${MODE_LABELS[mode]} requires a valid API v2 restoration_settings payload, which this UI does not collect yet. Submission is blocked until restoration settings and a verified restoration/demosaic worker are available.`,
  };
}

function routeCheck(health: HealthProbe): PreflightCheck {
  const base = { id: 'api-v2-route', label: 'API v2 route' };
  switch (health.kind) {
    case 'pending':
      return { ...base, status: 'pending', detail: 'Checking GET /api/v2/health.' };
    case 'valid':
      return {
        ...base,
        status: 'ready',
        detail: `GET /api/v2/health is valid (protocol 2, core ${health.coreVersion || 'version not reported'}).`,
      };
    case 'route-missing':
      return { ...base, status: 'blocked', detail: 'GET /api/v2/health returned 404. The connected core does not expose API v2 routes.' };
    case 'invalid':
      return { ...base, status: 'blocked', detail: `GET /api/v2/health responded with an unexpected body. ${health.message}` };
    case 'unavailable':
      return { ...base, status: 'blocked', detail: `API v2 is unavailable: ${health.message}` };
  }
}

function workersCheck(health: HealthProbe): PreflightCheck {
  const base = { id: 'processing-workers', label: 'Processing workers' };
  if (health.kind === 'pending') {
    return { ...base, status: 'pending', detail: 'Waiting for GET /api/v2/health to report processing_workers_ready.' };
  }
  if (health.kind !== 'valid') {
    return { ...base, status: 'blocked', detail: 'Not verified: API v2 health is unavailable.' };
  }
  if (health.processingWorkersReady) {
    return { ...base, status: 'ready', detail: 'processing_workers_ready is true.' };
  }
  return {
    ...base,
    status: 'blocked',
    detail: 'processing_workers_ready is false. This core build has no connected video processing worker, so batches and jobs cannot be queued.',
  };
}

function modelCheck(models: ModelsProbe, settings: UpscaleSettings): PreflightCheck {
  const base = { id: 'model-selection', label: 'Selected model' };
  if (models.kind === 'pending') {
    return { ...base, status: 'pending', detail: 'Checking GET /api/v2/models.' };
  }
  if (models.kind === 'failed') {
    return { ...base, status: 'blocked', detail: `Model registry unavailable: ${models.message}` };
  }
  // The client rejects model_id "auto" at submission, so a concrete selectable model must be chosen.
  if (settings.model_id === 'auto') {
    return { ...base, status: 'blocked', detail: 'Choose a specific model. "auto" is not accepted for submission.' };
  }
  const model = models.models.find((candidate) => candidate.model_id === settings.model_id);
  if (!model) {
    return { ...base, status: 'blocked', detail: `${settings.model_id} is not in the core model registry.` };
  }
  const name = model.display_name || model.model_id;
  if (model.family !== settings.family) {
    return { ...base, status: 'blocked', detail: `${name} is a ${model.family} model, but the selected family is ${settings.family}.` };
  }
  if (!model.selectable) {
    return { ...base, status: 'blocked', detail: `${name} is not selectable (verification: ${model.verification_state}).` };
  }
  return { ...base, status: 'ready', detail: `${name} is selectable.` };
}

export function subtitleReadinessChecks(
  mode: SubtitleMode,
  health: HealthProbe,
  subtitleWorkflow: SubtitleWorkflowSettings,
): PreflightCheck[] {
  const contractSupported = isNir014ContractSubtitleMode(mode);
  const skipCheck: PreflightCheck = !subtitleWorkflow.skip_if_subtitles_exist
    ? {
        id: 'subtitle-skip-policy',
        label: 'Existing subtitle skip policy',
        status: 'blocked',
        detail: SUBTITLE_WORKFLOW_POLICIES.existingSubtitles.noSkipDetail,
      }
    : health.kind === 'pending'
      ? {
          id: 'subtitle-skip-policy',
          label: 'Existing subtitle skip policy',
          status: 'pending',
          detail: 'Waiting for API v2 health before verifying backend skip/preserve handling for existing subtitles.',
        }
      : health.kind !== 'valid'
        ? {
            id: 'subtitle-skip-policy',
            label: 'Existing subtitle skip policy',
            status: 'blocked',
            detail: 'Backend skip/preserve policy for existing subtitles cannot be verified while API v2 health is unavailable.',
          }
        : !contractSupported
          ? {
              id: 'subtitle-skip-policy',
              label: 'Existing subtitle skip policy',
              status: 'blocked',
              detail: `The connected API v2 backend does not report readiness or executor support for ${MODE_LABELS[mode]} (${mode}), so backend skip/preserve handling cannot be verified.`,
            }
          : {
              id: 'subtitle-skip-policy',
              label: 'Existing subtitle skip policy',
              status: 'ready',
              detail: SUBTITLE_WORKFLOW_POLICIES.existingSubtitles.skipDetail,
            };

  const checkpointSupported = isValidSubtitleCheckpoint(subtitleWorkflow.checkpoint);
  const checkpointDetail = checkpointSupported
    ? `No API v2 subtitle readiness probe exists for this mode. Backend NIR-013/NIR-014 only accepts ${NIR013_PINNED_CHECKPOINT}, and local model weights and runtime readiness are not verified.`
    : `Unsupported checkpoint ${String(subtitleWorkflow.checkpoint)} (backend rejects non-${NIR013_PINNED_CHECKPOINT} values as unknown_checkpoint).`;

  if (!contractSupported) {
    return [
      {
        id: 'subtitle-mode-support',
        label: 'Subtitle workflow mode support',
        status: 'blocked',
        detail: `${MODE_LABELS[mode]} (${mode}) is gated in this build until the connected API v2 backend exposes readiness and executor support for this combined mode. Submission stays blocked.`,
      },
      {
        id: 'subtitle-engine-readiness',
        label: 'Subtitle engine readiness',
        status: 'blocked',
        detail: checkpointDetail,
      },
      skipCheck,
      {
        id: 'subtitle-source-media',
        label: 'Input media and container support',
        status: health.kind === 'valid' ? 'pending' : 'blocked',
        detail: health.kind === 'valid'
          ? 'Audio/subtitle stream counts and container compatibility have not been probed for these inputs.'
          : 'Source stream and container checks require the unavailable backend.',
      },
    ];
  }

  if (!checkpointSupported) {
    return [
      {
        id: 'subtitle-mode-support',
        label: 'Subtitle workflow mode support',
        status: health.kind === 'pending' ? 'pending' : 'blocked',
        detail: health.kind === 'valid'
          ? 'The connected API v2 health and capabilities contracts do not report subtitle mode support. Studio will not send a mutating create request as a probe, so submission stays disabled.'
          : health.kind === 'pending'
            ? 'Waiting for the API v2 health probe before checking subtitle workflow support.'
            : 'API v2 health is unavailable, so subtitle mode support cannot be checked.',
      },
      {
        id: 'subtitle-engine-readiness',
        label: 'Subtitle engine readiness',
        status: 'blocked',
        detail: checkpointDetail,
      },
      skipCheck,
      {
        id: 'subtitle-source-media',
        label: 'Input media and container support',
        status: health.kind === 'valid' || health.kind === 'pending' ? 'pending' : 'blocked',
        detail: health.kind === 'valid'
          ? 'Audio/subtitle stream counts and container compatibility are only checked by the backend during request handling.'
          : health.kind === 'pending'
            ? 'Audio/subtitle streams and container compatibility have not been checked for these inputs.'
            : 'Source stream and container checks require the unavailable backend.',
      },
    ];
  }

  if (health.kind === 'pending') {
    return [
      {
        id: 'subtitle-mode-support',
        label: 'Subtitle workflow mode support',
        status: 'pending',
        detail: 'Waiting for the API v2 health probe before checking subtitle workflow support.',
      },
      {
        id: 'subtitle-engine-readiness',
        label: 'Subtitle engine readiness',
        status: 'pending',
        detail: 'No subtitle engine readiness result has been reported yet.',
      },
      skipCheck,
      {
        id: 'subtitle-source-media',
        label: 'Input media and container support',
        status: 'pending',
        detail: 'Audio/subtitle streams and container compatibility have not been checked for these inputs.',
      },
    ];
  }

  if (health.kind !== 'valid') {
    return [
      {
        id: 'subtitle-mode-support',
        label: 'Subtitle workflow mode support',
        status: 'blocked',
        detail: 'API v2 health is unavailable, so subtitle mode support cannot be checked.',
      },
      {
        id: 'subtitle-engine-readiness',
        label: 'Subtitle engine readiness',
        status: 'blocked',
        detail: 'The subtitle engine cannot be checked while the API v2 route is unavailable.',
      },
      skipCheck,
      {
        id: 'subtitle-source-media',
        label: 'Input media and container support',
        status: 'blocked',
        detail: 'Source stream and container checks require the unavailable backend.',
      },
    ];
  }

  return [
    {
      id: 'subtitle-mode-support',
      label: 'Subtitle workflow mode support',
      status: 'blocked',
      detail: 'The connected API v2 health and capabilities contracts do not report subtitle mode support. Studio will not send a mutating create request as a probe, so submission stays disabled.',
    },
    {
      id: 'subtitle-engine-readiness',
      label: 'Subtitle engine readiness',
      status: 'blocked',
      detail: `No non-mutating API v2 subtitle engine readiness probe is exposed. Backend NIR-013/NIR-014 only accepts ${NIR013_PINNED_CHECKPOINT}, and local model weights and runtime readiness are not verified.`,
    },
    skipCheck,
    {
      id: 'subtitle-source-media',
      label: 'Input media and container support',
      status: 'pending',
      detail: 'Audio/subtitle stream counts and container compatibility are only checked by the backend during request handling.',
    },
  ];
}

function unsupportedModeCheck(mode: UpscaleMode): PreflightCheck | null {
  if (!isUnsupportedRestoreUpscaleMode(mode)) return null;
  return {
    id: 'mode-availability',
    label: 'Combined restore + upscale mode',
    status: 'blocked',
    detail: `${MODE_LABELS[mode]} (${mode}) is unavailable until a v2 executor implements combined restoration and upscaling.`,
  };
}

function pipelineReadinessCheck(capabilities: CapabilitiesProbe | undefined): PreflightCheck | null {
  if (!capabilities) return null;
  if (capabilities.state === 'pending') {
    return {
      id: 'pipeline-readiness',
      label: 'Pipeline readiness',
      status: 'pending',
      detail: 'Checking GET /api/v2/capabilities for pipeline component readiness.',
    };
  }
  if (capabilities.state === 'failed') {
    return {
      id: 'pipeline-readiness',
      label: 'Pipeline readiness',
      status: 'blocked',
      detail: `Capabilities probe unavailable: ${capabilities.message}`,
    };
  }
  const { pipeline } = capabilities.value;
  if (pipeline.available && pipeline.blocking_components.length === 0) {
    return {
      id: 'pipeline-readiness',
      label: 'Pipeline readiness',
      status: 'ready',
      detail: 'Core reports the v2 processing pipeline available with no blocking components.',
    };
  }
  const blocking = pipeline.blocking_components.length > 0
    ? pipeline.blocking_components
    : Object.entries(pipeline.components)
        .filter(([, component]) => !component.ready)
        .map(([name]) => name);
  const codePart = pipeline.reason_code ? ` [${pipeline.reason_code}]` : '';
  const blockingPart = blocking.length > 0 ? ` Blocking components: ${blocking.join(', ')}.` : '';
  const reasonPart = pipeline.reason ? ` ${pipeline.reason}` : '';
  return {
    id: 'pipeline-readiness',
    label: 'Pipeline readiness',
    status: 'blocked',
    detail: `Pipeline unavailable${codePart}.${blockingPart}${reasonPart}`.trim(),
  };
}

export function buildApiV2Readiness(
  health: HealthProbe,
  models: ModelsProbe,
  settings: UpscaleSettings,
  mode: UpscaleMode,
  subtitleWorkflow: SubtitleWorkflowSettings = {
    source_language: 'auto',
    output_language: 'en',
    skip_if_subtitles_exist: true,
    checkpoint: NIR013_PINNED_CHECKPOINT,
    device: 'auto',
  },
  capabilities?: CapabilitiesProbe,
): ApiV2Readiness {
  const route = routeCheck(health);
  const modeAvailability = unsupportedModeCheck(mode);
  const pipelineCheck = pipelineReadinessCheck(capabilities);
  const restoration = restorationSettingsCheck(mode);
  const needsUpscaleModel = modeNeedsUpscale(mode);
  const subtitleChecks = isSubtitleMode(mode)
    ? subtitleReadinessChecks(mode, health, subtitleWorkflow)
    : [];
  const checks = [
    route,
    workersCheck(health),
    ...(pipelineCheck ? [pipelineCheck] : []),
    ...(modeAvailability ? [modeAvailability] : []),
    ...(needsUpscaleModel ? [modelCheck(models, settings)] : []),
    ...(restoration ? [restoration] : []),
    ...subtitleChecks,
  ];
  const ready = checks.every((check) => check.status === 'ready');
  const firstIssue = checks.find((check) => check.status === 'blocked')
    ?? checks.find((check) => check.status === 'pending');
  const connectionLabel = ready
    ? 'API v2 ready'
    : health.kind === 'valid'
      ? (isSubtitleMode(mode) ? 'Subtitle readiness blocked' : 'API v2 blocked')
      : health.kind === 'pending'
        ? 'Checking API v2'
        : 'API v2 unavailable';
  return {
    ready,
    connectionLabel,
    summary: ready
      ? isSubtitleMode(mode)
        ? 'Subtitle workflow, engine, and processing-worker readiness were verified.'
        : 'API v2 preflight passed: health is valid, processing workers are ready, and the selected model is selectable.'
      : `Submission blocked. ${firstIssue ? `${firstIssue.label}: ${firstIssue.detail}` : 'Preflight has not reported.'}`,
    checks,
    backendAvailability: {
      connected: health.kind === 'valid',
      protocolVersion: health.kind === 'valid' ? 2 : null,
      statusMessage: route.detail,
    },
  };
}
