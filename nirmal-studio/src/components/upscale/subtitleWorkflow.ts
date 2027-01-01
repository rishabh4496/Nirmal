/**
 * Pure NIR-015 subtitle workflow contract, payload builders, policy labels,
 * and fail-closed readiness gates shared by Studio UI and unit tests.
 *
 * Truthfulness rules:
 * - Never mark subtitle generation, language detection, existing-subtitle
 *   inspection, or processing workers ready without an explicit backend probe.
 * - Emit only wire keys explicitly supported by the API v2 subtitle settings.
 * - Every API v2 mode is requestable only after live health, pipeline, model,
 *   and subtitle readiness checks prove the components required by that mode.
 */

import {
  DEFAULT_RESTORATION_SETTINGS_V2,
  type CapabilitiesV2Response,
  type ModelDescriptorV2,
  type RestorationSettingsSubset,
} from '../../lib/upscaleApiV2.ts';
import { SUPPORTED_SUBTITLE_CHECKPOINTS } from './types.ts';
import type {
  BackendAvailability,
  ConvertSettings,
  DraftSourceItem,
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

/** All subtitle-bearing modes accepted by the frozen API v2 models_v2.py contract. */
export const NIR014_CONTRACT_SUBTITLE_MODES: readonly SubtitleMode[] = [
  'subtitle_only',
  'restore_only_and_subtitle',
  'upscale_only_and_subtitle',
  'restore_then_upscale_and_subtitle',
] as const;

/** Pinned checkpoint supported by backend NIR-013 (`engine.py`) and NIR-014 (`models_v2.py`). */
export const NIR013_PINNED_CHECKPOINT = 'faster-whisper-small' as const;

export interface DraftSourcesGateResult {
  allowed: boolean;
  message: string | null;
}

/**
 * Blocks queue submission until every source is an absolute local path whose
 * desktop path inspection has completed successfully.
 */
export function evaluateDraftSourcesGate(sources: readonly DraftSourceItem[]): DraftSourcesGateResult {
  if (sources.length === 0) {
    return { allowed: false, message: 'Add at least one file or folder before submitting.' };
  }

  const pendingSource = sources.find((source) => {
    const status = source.localCheck?.status;
    return status === 'checking'
      || (status === 'unchecked' && /\bchecking\b/i.test(source.localCheck?.message ?? ''));
  });
  if (pendingSource) {
    return { allowed: false, message: 'Validating source file paths…' };
  }

  for (const source of sources) {
    const path = typeof source.path === 'string' ? source.path.trim() : '';
    const name = draftSourceName(source, path);
    if (!path) {
      return { allowed: false, message: `Source "${name}" has an empty path. Select a local file or folder and add it again.` };
    }
    if (!isAbsoluteLocalSourcePath(path)) {
      return {
        allowed: false,
        message: `Source "${name}" is not an absolute local disk path. Select a local file or folder, or enter its full path.`,
      };
    }

    const check = source.localCheck;
    if (!check) {
      return {
        allowed: false,
        message: `Source "${name}" has not been validated. Add it from the desktop file picker or check that the local path exists.`,
      };
    }
    if (check.ok === false || check.status === 'missing' || check.status === 'unreadable'
      || check.status === 'reparse_blocked' || check.status === 'invalid') {
      const detail = check.message?.trim() || localCheckFailureDetail(check.status);
      return {
        allowed: false,
        message: `Cannot use source "${name}": ${detail} Choose an existing readable local file or folder and add it again.`,
      };
    }
    if (check.status !== 'exists') {
      const browserFallback = /desktop shell/i.test(check.message ?? '');
      return {
        allowed: false,
        message: browserFallback
          ? `Source "${name}" needs a local disk path check. Use the Nirmal Studio desktop app and select an existing local file or folder.`
          : `Source "${name}" is not validated yet. Wait for local path validation to finish before submitting.`,
      };
    }
  }

  return { allowed: true, message: null };
}

function isAbsoluteLocalSourcePath(path: string): boolean {
  return path.startsWith('/')
    || /^[A-Za-z]:[\\/]/.test(path)
    || path.startsWith('\\\\')
    || path.startsWith('//');
}

function draftSourceName(source: DraftSourceItem, trimmedPath: string): string {
  const normalized = trimmedPath.replace(/[\\/]+$/, '');
  const lastSeparator = Math.max(normalized.lastIndexOf('\\'), normalized.lastIndexOf('/'));
  return lastSeparator >= 0 ? normalized.slice(lastSeparator + 1) || source.kind : normalized || source.kind;
}

function localCheckFailureDetail(status: NonNullable<DraftSourceItem['localCheck']>['status']): string {
  switch (status) {
    case 'missing': return 'The path does not exist.';
    case 'unreadable': return 'The path could not be read.';
    case 'reparse_blocked': return 'The path contains a Windows reparse point.';
    case 'invalid': return 'The path is invalid.';
    default: return 'The path check failed.';
  }
}

export const MODE_LABELS: Record<UpscaleMode, string> = {
  upscale_only: 'Standalone upscaling',
  restore_only: 'Standalone demosaic (restore only)',
  restore_then_upscale: 'Restore + upscale',
  subtitle_only: 'Subtitles only',
  restore_only_and_subtitle: 'Standalone demosaic + subtitles',
  upscale_only_and_subtitle: 'Upscale + subtitles',
  restore_then_upscale_and_subtitle: 'Restore + upscale + subtitles',
  convert_only: 'Convert & Compress',
  convert_and_subtitle: 'Convert & Compress + Subtitles',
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
  | { kind: 'valid'; coreVersion: string; processingWorkersReady: boolean; subtitleReady?: boolean }
  | { kind: 'route-missing' }
  | { kind: 'invalid'; message: string }
  | { kind: 'unavailable'; message: string };

export type ModelsProbe =
  | { kind: 'pending' }
  | { kind: 'loaded'; models: ModelDescriptorV2[] }
  | { kind: 'failed'; message: string };

/** Kept as an empty compatibility export; no v2 mode is permanently unsupported. */
export const UNSUPPORTED_RESTORE_UPSCALE_MODES: readonly UpscaleMode[] = [];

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
  sourceLanguage: string | null;
  outputLanguage: 'en' | null;
  skipIfSubtitlesExist: boolean | null;
  outputContainer: OutputContainer;
  containerBehavior: string;
}

export interface ModeRequestDraft {
  mode: UpscaleMode;
  profile_id: null;
  restoration_settings: RestorationSettingsSubset | null;
  upscale: UpscaleSettings | null;
  subtitle: SubtitleSettings | null;
  convert?: ConvertSettings | null;
  output: OutputSettings;
  queueSettings: BatchQueueModeSummary;
}

// All 5 MIT-licensed Faster-Whisper checkpoints accepted by types.ts and backend models_v2.py.
export const SUBTITLE_CHECKPOINTS: readonly SubtitleCheckpoint[] = SUPPORTED_SUBTITLE_CHECKPOINTS;
const SUBTITLE_DEVICES: readonly SubtitleDevice[] = ['auto', 'cuda', 'cpu'];

export function isSubtitleMode(mode: UpscaleMode): mode is SubtitleMode {
  // Check convert_and_subtitle explicitly to keep legacy SUBTITLE_MODES array shape unchanged.
  return (SUBTITLE_MODES as readonly string[]).includes(mode) || mode === 'convert_and_subtitle';
}

export function modeNeedsConvert(mode: UpscaleMode): boolean {
  return mode === 'convert_only' || mode === 'convert_and_subtitle';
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
  return typeof value === 'string' && (SUPPORTED_SUBTITLE_CHECKPOINTS as readonly string[]).includes(value);
}

export function isValidSubtitleDevice(value: unknown): value is SubtitleDevice {
  return typeof value === 'string' && (SUBTITLE_DEVICES as readonly string[]).includes(value);
}

/** Extract only the supported wire fields from the subtitle workflow draft. */
export function toSubtitleWireSettings(settings: SubtitleWorkflowSettings): SubtitleSettings {
  return {
    checkpoint: settings.checkpoint,
    device: settings.device,
    ...(settings.vad_filter === undefined ? {} : { vad_filter: settings.vad_filter }),
    ...(settings.source_language === undefined || settings.source_language === 'auto'
      ? {}
      : { source_language: settings.source_language }),
    ...(settings.task === undefined ? {} : { task: settings.task }),
    ...(settings.sidecar_srt === undefined ? {} : { sidecar_srt: settings.sidecar_srt }),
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
    sourceLanguage: includesSubtitles ? subtitleWorkflow.source_language ?? 'auto' : null,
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
  restorationSettings?: RestorationSettingsSubset;
  convertSettings?: ConvertSettings | null;
}): ModeRequestDraft {
  const { mode, upscale, subtitleWorkflow, output, restorationSettings = DEFAULT_RESTORATION_SETTINGS_V2, convertSettings } = params;
  const includeConvert = modeNeedsConvert(mode) || (convertSettings !== undefined && convertSettings !== null);
  return {
    mode,
    profile_id: null,
    restoration_settings: modeNeedsRestoration(mode) ? restorationSettings : null,
    upscale: modeNeedsUpscale(mode) ? upscale : null,
    subtitle: isSubtitleMode(mode) ? toSubtitleWireSettings(subtitleWorkflow) : null,
    ...(includeConvert ? { convert: convertSettings ?? null } : {}),
    output,
    queueSettings: buildBatchQueueModeSummary(mode, subtitleWorkflow, output.container),
  };
}

export function restorationSettingsCheck(
  mode: UpscaleMode,
  settings?: RestorationSettingsSubset | null,
): PreflightCheck | null {
  if (!modeNeedsRestoration(mode) || settings) return null;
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
  if (settings.model_id === 'auto') {
    if (settings.family !== 'fast') {
      return { ...base, status: 'blocked', detail: 'Automatic model selection is limited to the fast family.' };
    }
    const model = models.models.find((candidate) => candidate.family === 'fast' && candidate.selectable);
    return model
      ? { ...base, status: 'ready', detail: `auto resolves to selectable fast model ${model.display_name || model.model_id}.` }
      : { ...base, status: 'blocked', detail: 'No selectable fast.* model is ready for automatic model selection.' };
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

function restorationModelCheck(
  settings: RestorationSettingsSubset,
  mode: UpscaleMode,
  capabilities: CapabilitiesProbe | undefined,
): PreflightCheck {
  const base = { id: 'restoration-model-selection', label: 'Selected restoration model' };
  if (!capabilities || capabilities.state === 'pending') {
    return { ...base, status: 'pending', detail: `Waiting for live readiness for ${settings.model_id}.` };
  }
  if (capabilities.state === 'failed') {
    return { ...base, status: 'blocked', detail: `Readiness for ${settings.model_id} is unavailable: ${capabilities.message}` };
  }
  const readyRestorationModels = capabilities.value.pipeline.modes?.[mode]?.restoration_models_ready;
  if (readyRestorationModels !== undefined) {
    return readyRestorationModels.includes(settings.model_id)
      ? { ...base, status: 'ready', detail: `${settings.model_id} is listed as ready for ${mode}.` }
      : { ...base, status: 'blocked', detail: `${settings.model_id} is not listed among the restoration models ready for ${mode}.` };
  }
  const components = capabilities.value.pipeline.components;
  const component = components[settings.model_id]
    ?? components.restore
    ?? components.restoration
    ?? components.demosaic;
  if (component) {
    const reason = component.reason ? ` ${component.reason}` : '';
    const reasonCode = component.reason_code ? ` (${component.reason_code})` : '';
    return {
      ...base,
      status: 'blocked',
      detail: component.ready && component.v2_bound
        ? `The restore component is ready, but the core did not identify ${settings.model_id} as ready for ${mode}.`
        : `${settings.model_id} is not ready or not bound to the API v2 executor${reasonCode}.${reason}`.trim(),
    };
  }
  return {
    ...base,
    status: 'blocked',
    detail: `${settings.model_id} readiness is unverified because the core did not report model-specific restoration readiness for ${mode}.`,
  };
}

export function subtitleReadinessChecks(
  mode: SubtitleMode,
  health: HealthProbe,
  subtitleWorkflow: SubtitleWorkflowSettings,
  capabilities?: CapabilitiesProbe,
): PreflightCheck[] {
  const modeLabel = MODE_LABELS[mode];
  const engineCheckBase = { id: 'subtitle-engine-readiness', label: 'Subtitle engine readiness' };
  const reportedSubtitleComponent = capabilities?.state === 'loaded'
    ? capabilities.value.pipeline.components.subtitles
    : undefined;
  const capabilitiesExplicitlyBlockSubtitle = capabilities?.state === 'loaded'
    && (capabilities.value.subtitle_ready === false
      || (reportedSubtitleComponent !== undefined && (!reportedSubtitleComponent.ready || !reportedSubtitleComponent.v2_bound)));
  let engineStatus: PreflightCheck['status'] = 'blocked';
  let engineDetail = 'Subtitle engine readiness is unverified.';
  if (health.kind === 'pending') {
    engineStatus = 'pending';
    engineDetail = 'Waiting for GET /api/v2/health to report subtitle readiness.';
  } else if (health.kind !== 'valid') {
    engineDetail = 'Subtitle readiness cannot be checked while API v2 health is unavailable.';
  } else if (mode !== 'subtitle_only' && !health.processingWorkersReady) {
    engineDetail = 'processing_workers_ready is false; the backend cannot accept this processing job.';
  } else if (health.subtitleReady === false || capabilitiesExplicitlyBlockSubtitle) {
    engineDetail = health.subtitleReady === false
      ? 'subtitle_ready is false; the local subtitle engine or selected checkpoint is unavailable.'
      : reportedSubtitleComponent?.reason
        ? `Subtitle capability reports unavailable: ${reportedSubtitleComponent.reason}`
        : 'Capabilities report subtitle readiness as false or the subtitle component is not bound to the v2 executor.';
  } else if (health.subtitleReady === true) {
    engineStatus = 'ready';
    engineDetail = 'subtitle_ready is true for the connected API v2 health session.';
  } else if (capabilities?.state === 'pending' || capabilities === undefined) {
    engineStatus = 'pending';
    engineDetail = 'Waiting for subtitle readiness in GET /api/v2/capabilities.';
  } else if (capabilities.state === 'failed') {
    engineDetail = `Subtitle readiness is unavailable: ${capabilities.message}`;
  } else if (capabilities.value.subtitle_ready === true) {
    engineStatus = 'ready';
    engineDetail = 'subtitle_ready is true in the connected API v2 capabilities response.';
  } else if (capabilities.value.subtitle_ready === false) {
    engineDetail = 'subtitle_ready is false in the connected API v2 capabilities response.';
  } else {
    const subtitleComponent = capabilities.value.pipeline.components.subtitles;
    if (subtitleComponent?.ready === true && subtitleComponent.v2_bound) {
      engineStatus = 'ready';
      engineDetail = 'The subtitle component is ready and bound to the API v2 executor.';
    } else if (subtitleComponent) {
      engineDetail = subtitleComponent.reason
        ? `Subtitle component is not ready: ${subtitleComponent.reason}`
        : 'The subtitle component is not both ready and bound to the API v2 executor.';
    } else {
    engineDetail = `The API v2 server did not report subtitle_ready or a bound subtitle component for ${modeLabel}.`;
    }
  }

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
        : {
            id: 'subtitle-skip-policy',
            label: 'Existing subtitle skip policy',
            status: 'ready',
            detail: SUBTITLE_WORKFLOW_POLICIES.existingSubtitles.skipDetail,
          };
  const checkpointSupported = isValidSubtitleCheckpoint(subtitleWorkflow.checkpoint);
  if (!checkpointSupported) {
    engineStatus = 'blocked';
    engineDetail = `Unsupported checkpoint ${String(subtitleWorkflow.checkpoint)} (unknown_checkpoint; supported checkpoints: ${SUPPORTED_SUBTITLE_CHECKPOINTS.join(', ')}).`;
  }
  const sourceCheck: PreflightCheck = health.kind === 'valid'
    ? {
        id: 'subtitle-source-media',
        label: 'Input media and container support',
        status: 'ready',
        detail: 'The backend validates input streams and container compatibility during batch or job creation.',
      }
    : health.kind === 'pending'
      ? {
          id: 'subtitle-source-media',
          label: 'Input media and container support',
          status: 'pending',
          detail: 'Input stream and container checks will run after the API v2 health probe completes.',
        }
      : {
          id: 'subtitle-source-media',
          label: 'Input media and container support',
          status: 'blocked',
          detail: 'Source stream and container checks require the unavailable backend.',
        };
  return [
    {
      id: 'subtitle-mode-support',
      label: 'Subtitle workflow mode support',
      status: engineStatus,
      detail: engineDetail,
    },
    { ...engineCheckBase, status: engineStatus, detail: engineDetail },
    skipCheck,
    sourceCheck,
  ];
}

function pipelineReadinessCheck(capabilities: CapabilitiesProbe | undefined): PreflightCheck {
  if (!capabilities) {
    return {
      id: 'pipeline-readiness',
      label: 'Pipeline readiness',
      status: 'pending',
      detail: 'Waiting for GET /api/v2/capabilities before submission can be enabled.',
    };
  }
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
  if (pipeline.available) {
    return {
      id: 'pipeline-readiness',
      label: 'Pipeline readiness',
      status: 'ready',
      detail: 'Core reports the v2 processing pipeline available.',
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

function muxerReadinessCheck(capabilities: CapabilitiesProbe | undefined): PreflightCheck {
  const base = { id: 'muxer-readiness', label: 'Muxer / encoder readiness' };
  if (!capabilities || capabilities.state === 'pending') {
    return { ...base, status: 'pending', detail: 'Checking GET /api/v2/capabilities for muxer readiness.' };
  }
  if (capabilities.state === 'failed') {
    return { ...base, status: 'blocked', detail: `Capabilities probe unavailable: ${capabilities.message}` };
  }
  const muxer = capabilities.value.pipeline.components.muxer;
  if (!muxer) {
    return { ...base, status: 'blocked', detail: 'Capabilities response did not report muxer readiness.' };
  }
  if (muxer.ready && muxer.v2_bound) {
    return { ...base, status: 'ready', detail: 'Muxer and encoder runtime (FFmpeg/ffprobe) is ready for conversion.' };
  }
  const codePart = muxer.reason_code ? ` (${muxer.reason_code})` : '';
  const reasonPart = muxer.reason ? ` ${muxer.reason}` : '';
  return { ...base, status: 'blocked', detail: `Muxer runtime is not ready${codePart}.${reasonPart}`.trim() };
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
  restorationSettings: RestorationSettingsSubset = DEFAULT_RESTORATION_SETTINGS_V2,
): ApiV2Readiness {
  const route = routeCheck(health);
  const subtitleOnly = mode === 'subtitle_only';
  const convertMode = modeNeedsConvert(mode);
  const pipelineCheck = subtitleOnly
    ? null
    : convertMode
      ? muxerReadinessCheck(capabilities)
      : pipelineReadinessCheck(capabilities);
  const restoration = restorationSettingsCheck(mode, restorationSettings);
  const restorationModel = modeNeedsRestoration(mode) ? restorationModelCheck(restorationSettings, mode, capabilities) : null;
  const needsUpscaleModel = modeNeedsUpscale(mode);
  const subtitleChecks = isSubtitleMode(mode)
    ? subtitleReadinessChecks(mode, health, subtitleWorkflow, capabilities)
    : [];
  const checks = [
    route,
    ...(subtitleOnly ? [] : [workersCheck(health)]),
    ...(pipelineCheck ? [pipelineCheck] : []),
    ...(needsUpscaleModel ? [modelCheck(models, settings)] : []),
    ...(restoration ? [restoration] : []),
    ...(restorationModel ? [restorationModel] : []),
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
      ? subtitleOnly
        ? 'Subtitle engine readiness was verified.'
        : isSubtitleMode(mode)
          ? 'Subtitle engine, pipeline, and processing-worker readiness were verified.'
          : convertMode
            ? 'API v2 preflight passed: muxer and processing workers are ready for conversion.'
            : needsUpscaleModel
              ? 'API v2 preflight passed: pipeline and processing workers are ready, and the selected model is selectable.'
              : 'API v2 preflight passed: pipeline and processing workers are ready for restoration.'
      : `Submission blocked. ${firstIssue ? `${firstIssue.label}: ${firstIssue.detail}` : 'Preflight has not reported.'}`,
    checks,
    backendAvailability: {
      connected: health.kind === 'valid',
      protocolVersion: health.kind === 'valid' ? 2 : null,
      statusMessage: route.detail,
    },
  };
}
