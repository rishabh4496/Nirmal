/**
 * RFC v2 Upscaler contract types for Nirmal Studio.
 * Self-contained mirror of `docs/nirmal_rfc_v2_upscaler.md` (protocol_version: 2).
 */

export type UpscaleMode = 'restore_only' | 'upscale_only' | 'restore_then_upscale';

export type UpscaleFamily = 'fast' | 'temporal' | 'generative';

export type QualityPreset = 'fast' | 'balanced' | 'detail';

export type UpscaleScaleFactor = 1.5 | 2.0 | 4.0;

export type UpscaleScale =
  | { kind: 'factor'; value: UpscaleScaleFactor }
  | { kind: 'target'; width: number; height: number };

export type TargetPolicy = 'preserve_aspect' | 'crop' | 'pad';

export type TemporalStability = 'native' | 'off' | 'flow_confidence';

export type DetailSynthesis = 'conservative' | 'balanced' | 'high';

export type DevicePolicy = 'auto' | 'explicit';

export type SegmentationMode = 'auto' | boolean;

export type SegmentationSettings = {
  enabled: SegmentationMode;
  target_part_duration_seconds: number;
  hard_cut_snap_tolerance_seconds: number;
  keep_parts: boolean;
};

export type OutputContainer = 'auto' | 'mp4' | 'mkv';

export type OutputCodec = 'h264' | 'hevc' | 'av1';

export type OutputQuality = 'same_as_source' | 'higher';

export type OverwritePolicy = 'reject' | 'replace';

export type ColorPolicy = 'sdr_bt709_only';

export type SourceEntry = {
  kind: 'file' | 'directory';
  path: string;
};

export type UpscaleSettings = {
  family: UpscaleFamily;
  model_id: string;
  quality_preset: QualityPreset;
  scale: UpscaleScale;
  target_policy: TargetPolicy;
  temporal_stability: TemporalStability;
  detail_synthesis: DetailSynthesis;
  device_policy: DevicePolicy;
  device_ids: string[];
  tile_size: number | null;
  tile_overlap: number | null;
  segmentation: SegmentationSettings;
};

export type OutputSettings = {
  output_root: string;
  temp_root: string | null;
  container: OutputContainer;
  codec: OutputCodec;
  quality: OutputQuality;
  overwrite: OverwritePolicy;
  color_policy: ColorPolicy;
};

export type ApiV2Error = {
  code: string;
  message: string;
  retryable?: boolean;
  details?: Record<string, unknown>;
};

export type BatchItemState =
  | 'queued'
  | 'rejected'
  | 'probing'
  | 'scanning'
  | 'restoring'
  | 'verifying'
  | 'upscaling'
  | 'output_verifying'
  | 'assembling'
  | 'paused'
  | 'stopping'
  | 'stopped'
  | 'cancelling'
  | 'completed'
  | 'failed'
  | 'cancelled';

export type PartState =
  | 'queued'
  | 'processing'
  | 'finalizing'
  | 'ready'
  | 'partial_ready'
  | 'failed';

export type PartVerificationSummaryView = {
  verdict?: string | null;
  summary?: string | null;
};

export type PartManifestView = {
  part_id: string;
  part_index: number;
  start_frame: number | null;
  end_frame: number | null;
  first_pts?: string | number | null;
  last_pts?: string | number | null;
  time_base?: string | null;
  state: PartState;
  output_path: string | null;
  content_hash?: string | null;
  frame_count?: number | null;
  current_frame?: number | null;
  progress_percent?: number | null;
  verification?: PartVerificationSummaryView | string | null;
  error?: ApiV2Error | string | null;
};

export type PartialOutputView = {
  output_path: string | null;
  included_part_ids: string[];
  start_frame?: number | null;
  end_frame?: number | null;
  first_pts?: string | number | null;
  last_pts?: string | number | null;
  time_base?: string | null;
  frame_count?: number | null;
  verification?: PartVerificationSummaryView | string | null;
  assembly_error?: string | null;
};

export type BatchItemView = {
  input: string;
  job_id: string | null;
  state: BatchItemState;
  error: ApiV2Error | null;
  stage?: string | null;
  output_path?: string | null;
  note?: string | null;
  parts?: PartManifestView[];
  ready_part_paths?: string[];
  partial_output_path?: string | null;
  partial_output?: PartialOutputView | null;
  resume_eligible?: boolean | null;
  completed_percent?: number | null;
  last_committed_frame?: number | null;
  last_committed_pts?: string | number | null;
  assembly_error?: string | null;
  draining?: boolean | null;
};

export type BatchSettingsSnapshotView = {
  mode: UpscaleMode;
  upscale_family?: UpscaleFamily | null;
  upscale_model_id?: string | null;
  upscale_scale?: string | null;
  segmentation_summary?: string | null;
  output_root: string;
  container: OutputContainer;
  codec: OutputCodec;
  overwrite: OverwritePolicy;
  color_policy: ColorPolicy;
  restoration_profile_id?: string | null;
};

export type DraftBatchView = {
  id: string;
  label: string;
  mode: UpscaleMode;
  recursive: boolean;
  sources: DraftSourceItem[];
  settings_snapshot: BatchSettingsSnapshotView;
  blocker_reason?: string | null;
};

export type BatchSummaryView = {
  batch_id: string;
  state: string;
  accepted_count: number;
  rejected_count: number;
  settings_revision?: number | null;
  last_event_cursor?: number | null;
  mode?: UpscaleMode | null;
  settings_snapshot?: BatchSettingsSnapshotView | null;
  items: BatchItemView[];
};

export type ModelDescriptorView = {
  model_id: string;
  display_name?: string;
  family: UpscaleFamily;
  verification_state: string;
  license_summary?: string | null;
  compatible?: boolean;
  notes?: string | null;
};

export type PreflightCheck = {
  id: string;
  label: string;
  status: 'ready' | 'warning' | 'blocked' | 'pending';
  detail: string;
};

export type DraftSourceItem = {
  id: string;
  kind: 'file' | 'directory';
  path: string;
  localCheck?: {
    status: 'unchecked' | 'exists' | 'missing' | 'reparse_blocked' | 'invalid';
    message?: string;
  };
};

export type BackendAvailability = {
  connected: boolean;
  protocolVersion: number | null;
  statusMessage: string;
};

export type StageKey =
  | 'scan'
  | 'restore'
  | 'verify'
  | 'upscale'
  | 'output_verify'
  | 'assemble';

export type UpscaleProgressSnapshot = {
  job_id?: string | null;
  model_id?: string | null;
  current_frame?: number | null;
  completed_windows?: number | null;
  total_windows?: number | null;
  effective_resolution?: string | null;
  effective_device?: string | null;
};

export const STAGE_ORDER: readonly StageKey[] = [
  'scan',
  'restore',
  'verify',
  'upscale',
  'output_verify',
  'assemble',
] as const;

export const MODE_DISPLAY_LABELS: Record<UpscaleMode, string> = {
  restore_only: 'Demosaic only',
  upscale_only: 'Upscale only',
  restore_then_upscale: 'Demosaic + Upscale',
};

export const PRESET_FAMILY_MAP: Record<QualityPreset, UpscaleFamily> = {
  fast: 'fast',
  balanced: 'temporal',
  detail: 'generative',
};

export const DEFAULT_SEGMENTATION_SETTINGS: SegmentationSettings = {
  enabled: 'auto',
  target_part_duration_seconds: 300,
  hard_cut_snap_tolerance_seconds: 30,
  keep_parts: true,
};

export function createDefaultUpscaleSettings(): UpscaleSettings {
  return {
    family: 'temporal',
    model_id: 'auto',
    quality_preset: 'balanced',
    scale: { kind: 'factor', value: 2.0 },
    target_policy: 'preserve_aspect',
    temporal_stability: 'native',
    detail_synthesis: 'balanced',
    device_policy: 'auto',
    device_ids: [],
    tile_size: null,
    tile_overlap: null,
    segmentation: { ...DEFAULT_SEGMENTATION_SETTINGS },
  };
}

export function createDefaultOutputSettings(outputRoot = ''): OutputSettings {
  return {
    output_root: outputRoot,
    temp_root: null,
    container: 'auto',
    codec: 'h264',
    quality: 'same_as_source',
    overwrite: 'reject',
    color_policy: 'sdr_bt709_only',
  };
}
