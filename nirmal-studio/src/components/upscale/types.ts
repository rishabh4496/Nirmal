export type UpscaleMode =
  | 'restore_only'
  | 'upscale_only'
  | 'restore_then_upscale'
  | 'subtitle_only'
  | 'restore_only_and_subtitle'
  | 'upscale_only_and_subtitle'
  | 'restore_then_upscale_and_subtitle'
  | 'convert_only'
  | 'convert_and_subtitle';
export type SubtitleMode =
  | 'subtitle_only'
  | 'restore_only_and_subtitle'
  | 'upscale_only_and_subtitle'
  | 'restore_then_upscale_and_subtitle'
  | 'convert_and_subtitle';
export const SUPPORTED_SUBTITLE_CHECKPOINTS = [
  'faster-whisper-tiny',
  'faster-whisper-base',
  'faster-whisper-small',
  'faster-whisper-medium',
  'faster-whisper-large-v3-turbo',
] as const;
export type SubtitleCheckpoint = typeof SUPPORTED_SUBTITLE_CHECKPOINTS[number];
export type SubtitleDevice = 'auto' | 'cuda' | 'cpu';
export type SubtitleSourceLanguage = string;
export type SubtitleOutputLanguage = 'en';
export type SubtitleSettings = {
  checkpoint: SubtitleCheckpoint;
  device: SubtitleDevice;
  vad_filter?: boolean;
  source_language?: string;
  task?: 'transcribe' | 'translate';
  sidecar_srt?: boolean;
};
export type SubtitleWorkflowSettings = {
  source_language?: SubtitleSourceLanguage;
  output_language: SubtitleOutputLanguage;
  skip_if_subtitles_exist: boolean;
  checkpoint: SubtitleCheckpoint;
  device: SubtitleDevice;
  vad_filter?: boolean;
  task?: 'transcribe' | 'translate';
  sidecar_srt?: boolean;
};
export type UpscaleFamily = 'fast' | 'temporal' | 'generative';
export type PerformanceMode = 'turbo_trt' | 'balanced' | 'cinema';
export const PERFORMANCE_MODES = ['turbo_trt', 'balanced', 'cinema'] as const;
export type FaceEnhancementBackend = 'auto' | 'codeformer' | 'gfpgan';
export const DEFAULT_PERFORMANCE_MODE: PerformanceMode = 'balanced';
export const DEFAULT_RESTORATION_SPECIALIST_SETTINGS = {
  restore_general_enabled: true,
  face_enhancement_enabled: false,
  face_backend: 'gfpgan',
  face_identity_lock_enabled: false,
  allow_non_commercial_identity_models: false,
  reference_face_path: null,
} as const;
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
export type ColorPolicy = 'sdr_bt709_only' | 'preserve_source';
export type ConvertPreset =
  | 'cinema_projector'
  | 'max_compress_5x'
  | 'universal_tv_mobile'
  | 'rtx_turbo_gpu'
  | 'custom';
export type ConvertRateMode = 'target_vmaf' | 'target_size' | 'crf';
export type ConvertEncoderPreference = 'auto' | 'nvenc' | 'cpu';
export type ConvertAudioMode = 'copy' | 'aac_192k' | 'opus_128k';
export type ConvertDenoiseMode = 'off' | 'light_hqdn3d' | 'vulkan_nlmeans';

export interface ConvertSettings {
  preset: ConvertPreset;
  codec: 'av1' | 'hevc' | 'h264';
  bit_depth: 8 | 10;
  rate_mode: ConvertRateMode;
  target_vmaf: number;
  target_size_mb: number | null;
  target_size_percent: number | null;
  crf: number | null;
  min_vmaf_floor: number;
  encoder_preference: ConvertEncoderPreference;
  audio_mode: ConvertAudioMode;
  deband: boolean;
  denoise: ConvertDenoiseMode;
  film_grain: number;
  sharpen: number;
  faststart: boolean;
}

export interface ConvertResultSummary {
  input_bytes: number | null;
  output_bytes: number | null;
  compression_ratio: number | null;
  chosen_crf: number | null;
  vmaf_score: number | null;
  xpsnr: number | null;
  encoder_used: string | null;
  bit_depth: number | null;
  faststart_verified: boolean | null;
  vmaf_floor_warning: boolean | null;
}

export const CONVERT_PRESET_DEFAULTS: Record<Exclude<ConvertPreset, 'custom'>, ConvertSettings> = {
  cinema_projector: {
    preset: 'cinema_projector',
    codec: 'av1',
    bit_depth: 10,
    rate_mode: 'target_vmaf',
    target_vmaf: 95.0,
    target_size_mb: null,
    target_size_percent: null,
    crf: null,
    min_vmaf_floor: 93.0,
    encoder_preference: 'auto',
    audio_mode: 'aac_192k',
    deband: false,
    denoise: 'off',
    film_grain: 0,
    sharpen: 0,
    faststart: true,
  },
  max_compress_5x: {
    preset: 'max_compress_5x',
    codec: 'av1',
    bit_depth: 10,
    rate_mode: 'target_size',
    target_vmaf: 95.0,
    target_size_mb: null,
    target_size_percent: 20,
    crf: null,
    min_vmaf_floor: 93.0,
    encoder_preference: 'auto',
    audio_mode: 'aac_192k',
    deband: true,
    denoise: 'off',
    film_grain: 8,
    sharpen: 0,
    faststart: true,
  },
  universal_tv_mobile: {
    preset: 'universal_tv_mobile',
    codec: 'hevc',
    bit_depth: 10,
    rate_mode: 'target_vmaf',
    target_vmaf: 95.0,
    target_size_mb: null,
    target_size_percent: null,
    crf: null,
    min_vmaf_floor: 93.0,
    encoder_preference: 'auto',
    audio_mode: 'aac_192k',
    deband: false,
    denoise: 'off',
    film_grain: 0,
    sharpen: 0,
    faststart: true,
  },
  rtx_turbo_gpu: {
    preset: 'rtx_turbo_gpu',
    codec: 'av1',
    bit_depth: 10,
    rate_mode: 'target_vmaf',
    target_vmaf: 94.0,
    target_size_mb: null,
    target_size_percent: null,
    crf: null,
    min_vmaf_floor: 93.0,
    encoder_preference: 'nvenc',
    audio_mode: 'aac_192k',
    deband: false,
    denoise: 'off',
    film_grain: 0,
    sharpen: 0,
    faststart: true,
  },
};

export function createDefaultConvertSettings(
  preset: Exclude<ConvertPreset, 'custom'> = 'cinema_projector',
): ConvertSettings {
  return { ...CONVERT_PRESET_DEFAULTS[preset] };
}
export const SPLICE_MODES = ['auto', 'smart_gop', 'full_reencode'] as const;
export type SpliceMode = typeof SPLICE_MODES[number];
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
  precision?: 'auto' | 'fp16' | 'fp32';
};

export type OutputSettings = {
  output_root: string;
  temp_root: string | null;
  container: OutputContainer;
  codec: OutputCodec;
  quality: OutputQuality;
  overwrite: OverwritePolicy;
  color_policy: ColorPolicy;
  encoder_preference?: 'auto' | 'nvenc' | 'cpu';
  splice_mode?: SpliceMode;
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
  | 'cancelled'
  | 'skipped';

export type StageKey = 'scan' | 'restore' | 'verify' | 'upscale' | 'assemble' | 'output_verify';

export const STAGE_ORDER: readonly StageKey[] = [
  'scan',
  'restore',
  'verify',
  'upscale',
  'assemble',
  'output_verify',
] as const;

export type StageRunState = 'queued' | 'running' | 'paused' | 'completed' | 'failed' | 'skipped';

export type JobStageView = {
  stage: StageKey;
  attempt: number;
  state: StageRunState;
  at?: string | null;
  finished_at?: string | null;
  reason?: string | null;
  error?: ApiV2Error | null;
};

export type JobPartState = 'queued' | 'processing' | 'finalizing' | 'ready' | 'partial_ready' | 'failed';

export type VerificationVerdict = 'pass' | 'borderline' | 'fail';

export type PartVerificationSummary = {
  verdict: VerificationVerdict;
  playable?: boolean;
  frame_count?: number | null;
  first_pts?: number | null;
  last_pts?: number | null;
  time_base_num?: number | null;
  time_base_den?: number | null;
};

export type JobPartView = {
  part_id: string;
  job_id: string;
  part_index: number;
  start_frame: number;
  end_frame: number;
  first_pts: number;
  last_pts: number;
  time_base_num: number;
  time_base_den: number;
  engine_context_start?: number;
  engine_context_end?: number;
  state: JobPartState;
  output_relpath: string;
  sha256: string | null;
  frame_count: number | null;
  verification_result: PartVerificationSummary | null;
  failure_details: ApiV2Error | null;
  current_frame?: number | null;
  progress?: number | null;
};

export type PartialOutputView = {
  output_path: string;
  included_part_ids: string[];
  start_frame: number | null;
  end_frame: number | null;
  first_pts: number | null;
  last_pts: number | null;
  time_base_num: number | null;
  time_base_den: number | null;
  frame_count: number | null;
  verified: boolean;
  verification_verdict: VerificationVerdict | null;
  playable: boolean | null;
  source: 'event' | 'snapshot';
};

export type StoppedJobSummary = {
  ready_part_ids: string[];
  partial_ready_part_ids: string[];
  partial_output_path: string | null;
  resume_eligible: boolean | null;
  assembly_error: ApiV2Error | null;
  last_committed_frame: number | null;
  last_committed_pts: number | null;
  draining: boolean;
  /** Server-reported value from `job.stopped`; displayed only when backed by known frame totals. */
  server_completed_percent: number | null;
};

export type UpscaleProfileView = {
  model_id: string | null;
  vram_bytes: number | null;
  ram_bytes: number | null;
  elapsed_seconds: number | null;
  selected_device: string | null;
  device_rationale: string | null;
};

export type OutputVerificationCheck = {
  name: string;
  verdict: VerificationVerdict;
  measured: number | string | boolean | null;
  expected?: number | string | boolean | null;
  detail?: string | null;
};

export type OutputVerificationView = {
  verdict: VerificationVerdict;
  checks: OutputVerificationCheck[];
};

export type ThroughputUnit = 'frames/s' | 'windows/s';

export type TelemetrySample = {
  timestampMs: number;
  value: number;
  unit: 'frames' | 'windows';
  stage: StageKey | null;
  modelId: string | null;
};

export type ObservedThroughput = {
  value: number;
  unit: ThroughputUnit;
  sampleCount: number;
  spanSeconds: number;
};

export type ObservedEta = {
  seconds: number;
  sampleCount: number;
  spanSeconds: number;
  basis: 'windows' | 'frames';
};

export type ProgressMeasurement = {
  /** Real fraction in [0, 1] when a backend numerator and positive denominator exist; otherwise null. */
  ratio: number | null;
  label: string;
  ariaValueNow?: number;
  ariaValueMax?: number;
  ariaValueText: string;
  scope: 'windows' | 'frames' | 'parts' | 'unavailable';
};

/** Only real backend telemetry belongs here. No client-side percentages are inferred. */
export type UpscaleProgressSnapshot = {
  job_id?: string | null;
  model_id?: string | null;
  current_frame?: number | null;
  current_window?: number | null;
  completed_windows?: number | null;
  total_windows?: number | null;
  effective_resolution?: string | null;
  effective_device?: string | null;
};

export type BatchItemView = {
  input: string;
  job_id: string | null;
  state: BatchItemState;
  error: ApiV2Error | null;
  reason?: string | null;
  stage?: StageKey | null;
  stages?: JobStageView[];
  output_path?: string | null;
  output_path_verified?: boolean;
  output_root?: string | null;
  temp_root?: string | null;
  requested_action?: string | null;
  resume_eligible?: boolean | null;
  /** Strictly a per-job `job_seq` cursor (never a per-batch `batch_seq`). */
  event_cursor?: number;
  progress?: UpscaleProgressSnapshot | null;
  profile?: UpscaleProfileView | null;
  output_verification?: OutputVerificationView | null;
  parts?: JobPartView[];
  ready_part_paths?: string[];
  partial_output?: PartialOutputView | null;
  stopped_summary?: StoppedJobSummary | null;
  total_frames_planned?: number | null;
  frame_samples?: TelemetrySample[];
  window_samples?: TelemetrySample[];
  observed_throughput?: ObservedThroughput | null;
  observed_eta?: ObservedEta | null;
  telemetry_stalled?: boolean;
  note?: string | null;
  updated_at?: string | null;
};

export type BatchSummaryView = {
  batch_id: string;
  state: string;
  accepted_count: number;
  rejected_count: number;
  skipped_count?: number;
  settings_revision?: number | null;
  /** Strictly a per-batch `batch_seq` cursor (never a per-job `job_seq`). */
  event_cursor?: number;
  output_root?: string | null;
  temp_root?: string | null;
  output_container?: OutputContainer | null;
  subtitle_workflow?: SubtitleWorkflowSettings | null;
  mode?: UpscaleMode | null;
  created_at?: string | null;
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
    status: 'unchecked' | 'checking' | 'exists' | 'missing' | 'unreadable' | 'reparse_blocked' | 'invalid';
    /** Compatibility with local inspectors that expose a direct success flag. */
    ok?: boolean;
    message?: string;
  };
};

export type BackendAvailability = {
  connected: boolean;
  protocolVersion: number | null;
  statusMessage: string;
};

export type StreamStatusView = {
  state:
    | 'unconfigured'
    | 'idle'
    | 'connecting'
    | 'authenticating'
    | 'connected'
    | 'reconnecting'
    | 'polling'
    | 'failed'
    | 'error'
    | 'closed';
  message: string;
};

export const PRESET_FAMILY_MAP: Record<QualityPreset, UpscaleFamily> = {
  fast: 'fast',
  balanced: 'temporal',
  detail: 'generative',
};

export function createDefaultUpscaleSettings(): UpscaleSettings {
  return {
    family: 'fast',
    model_id: 'fast.span',
    quality_preset: 'balanced',
    scale: { kind: 'factor', value: 4.0 },
    target_policy: 'preserve_aspect',
    temporal_stability: 'off',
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
    precision: 'auto',
  };
}

export function createDefaultSubtitleSettings(): SubtitleSettings {
  return {
    checkpoint: 'faster-whisper-small',
    device: 'auto',
  };
}

export function createDefaultSubtitleWorkflowSettings(): SubtitleWorkflowSettings {
  return {
    source_language: 'auto',
    output_language: 'en',
    skip_if_subtitles_exist: true,
    checkpoint: 'faster-whisper-small',
    device: 'auto',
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
    encoder_preference: 'auto',
    splice_mode: 'auto',
  };
}
