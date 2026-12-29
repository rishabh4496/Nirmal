export type UpscaleMode = 'upscale_only' | 'restore_then_upscale';
export type UpscaleFamily = 'fast' | 'temporal' | 'generative';
export type QualityPreset = 'fast' | 'balanced' | 'detail';
export type UpscaleScale =
  | { kind: 'factor'; value: 1.5 | 2.0 | 4.0 }
  | { kind: 'target'; width: number; height: number };
export type TargetPolicy = 'preserve_aspect' | 'crop' | 'pad';
export type TemporalStability = 'native' | 'off' | 'flow_confidence';
export type DetailSynthesis = 'conservative' | 'balanced' | 'high';
export type DevicePolicy = 'auto' | 'explicit';
export type OutputContainer = 'auto' | 'mp4' | 'mkv';
export type OutputCodec = 'h264' | 'hevc' | 'av1';
export type OutputQuality = 'same_as_source' | 'higher';
export type OverwritePolicy = 'reject' | 'replace';
export type ColorPolicy = 'sdr_bt709_only';
export type SegmentationEnabled = 'auto' | 'true' | 'false';

export type SourceEntry = { kind: 'file' | 'directory'; path: string };

export type SegmentationSettings = {
  enabled: SegmentationEnabled;
  target_part_duration_seconds: number;
  hard_cut_snap_tolerance_seconds: number;
  keep_parts: boolean;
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

export type BatchItemView = {
  input: string;
  job_id: string | null;
  state: BatchItemState;
  error: ApiV2Error | null;
  stage?: string | null;
  output_path?: string | null;
  note?: string | null;
};

export type BatchSummaryView = {
  batch_id: string;
  state: string;
  accepted_count: number;
  rejected_count: number;
  settings_revision?: number | null;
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

export type StageKey = 'scan' | 'restore' | 'verify' | 'upscale' | 'output_verify' | 'assemble';

/** Only real backend telemetry belongs here. No client-side percentages are inferred. */
export type UpscaleProgressSnapshot = {
  job_id?: string | null;
  model_id?: string | null;
  current_frame?: number | null;
  completed_windows?: number | null;
  total_windows?: number | null;
  effective_resolution?: string | null;
  effective_device?: string | null;
};

export const PRESET_FAMILY_MAP: Record<QualityPreset, UpscaleFamily> = {
  fast: 'fast',
  balanced: 'temporal',
  detail: 'generative',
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
    segmentation: {
      enabled: 'auto',
      target_part_duration_seconds: 300,
      hard_cut_snap_tolerance_seconds: 30,
      keep_parts: true,
    },
  };
}

export function createDefaultOutputSettings(): OutputSettings {
  return {
    output_root: '',
    temp_root: null,
    container: 'auto',
    codec: 'h264',
    quality: 'same_as_source',
    overwrite: 'reject',
    color_policy: 'sdr_bt709_only',
  };
}
