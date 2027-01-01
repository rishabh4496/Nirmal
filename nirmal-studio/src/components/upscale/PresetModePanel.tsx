import type { ChangeEvent } from 'react';
import {
  DEFAULT_RESTORATION_SETTINGS_V2,
  type RestorationSettingsSubset,
} from '../../lib/upscaleApiV2';
import type {
  ModelDescriptorView,
  QualityPreset,
  UpscaleFamily,
  UpscaleMode,
  UpscaleSettings,
} from './types';
import { PRESET_FAMILY_MAP } from './types';
import { modeNeedsRestoration, modeNeedsUpscale } from './subtitleWorkflow';
import './upscale.css';

export type PresetModePanelProps = {
  mode: UpscaleMode;
  settings: UpscaleSettings;
  restorationSettings?: RestorationSettingsSubset;
  models?: ModelDescriptorView[] | null;
  combinedModesSupported?: boolean;
  onModeChange: (mode: UpscaleMode) => void;
  onSettingsChange: (settings: UpscaleSettings) => void;
  onRestorationSettingsChange?: (settings: RestorationSettingsSubset) => void;
};

const FAMILY_LABELS: Record<UpscaleFamily, string> = {
  fast: 'Fast',
  temporal: 'Temporal',
  generative: 'Generative detail',
};

const BUILTIN_FAST_MODELS: readonly { model_id: string; display_name: string }[] = [
  { model_id: 'fast.span', display_name: '4× SPAN' },
  { model_id: 'fast.realplksr', display_name: '4× RealPLKSR' },
  { model_id: 'fast.realesrgan-x4plus', display_name: '4× Real-ESRGAN x4plus' },
];

const PRESET_LABELS: Record<QualityPreset, string> = {
  fast: 'Fast',
  balanced: 'Balanced',
  detail: 'Detail',
};

function parseOptionalPositiveInteger(value: string): number | null {
  if (value.trim() === '') return null;
  const parsed = Number(value);
  return Number.isInteger(parsed) && parsed > 0 ? parsed : null;
}

export function PresetModePanel({
  mode,
  settings,
  restorationSettings = DEFAULT_RESTORATION_SETTINGS_V2,
  models,
  combinedModesSupported = false,
  onModeChange,
  onSettingsChange,
  onRestorationSettingsChange,
}: PresetModePanelProps) {
  const update = <K extends keyof UpscaleSettings>(key: K, value: UpscaleSettings[K]) => {
    onSettingsChange({ ...settings, [key]: value });
  };
  const updateRestoration = <K extends keyof RestorationSettingsSubset>(
    key: K,
    value: RestorationSettingsSubset[K],
  ) => {
    onRestorationSettingsChange?.({ ...restorationSettings, [key]: value });
  };
  const familyForPreset = PRESET_FAMILY_MAP[settings.quality_preset];
  const familyLocked = settings.family !== familyForPreset;
  const allModels = models ?? [];
  const matchingModels = allModels.filter((model) => model.family === settings.family);
  const hasTemporalRuntime = allModels.some((model) => model.family === 'temporal' && model.compatible !== false);
  const hasGenerativeRuntime = allModels.some((model) => model.family === 'generative' && model.compatible !== false);
  const isFamilyRunnable = (family: UpscaleFamily): boolean => {
    if (family === 'fast') return true;
    if (family === 'temporal') return hasTemporalRuntime;
    return hasGenerativeRuntime;
  };
  const isLtxRestoration = restorationSettings.model_id === 'kiyo-ltx-v1.2';
  const tilePairInvalid =
    (settings.tile_size === null) !== (settings.tile_overlap === null) ||
    (settings.tile_size !== null && settings.tile_size <= 0) ||
    (settings.tile_overlap !== null && settings.tile_overlap <= 0);
  const deviceIds = settings.device_ids.join(', ');

  const updateTargetDimension = (key: 'width' | 'height', event: ChangeEvent<HTMLInputElement>) => {
    if (settings.scale.kind !== 'target') return;
    const parsed = parseOptionalPositiveInteger(event.currentTarget.value);
    if (parsed !== null) update('scale', { ...settings.scale, [key]: parsed });
  };

  const showUpscaleControls = modeNeedsUpscale(mode);
  const showRestorationControls = modeNeedsRestoration(mode);

  return (
    <section className="nirmal-upscale-panel" aria-labelledby="nirmal-upscale-mode-title">
      <header className="nirmal-upscale-panel-head">
        <div>
          <p className="nirmal-upscale-eyebrow">WORKFLOW SETTINGS</p>
          <h2 id="nirmal-upscale-mode-title">Mode and quality</h2>
        </div>
        <span className="nirmal-upscale-protocol">API v2</span>
      </header>

      <div className="nirmal-upscale-grid">
        <label className="nirmal-upscale-field" htmlFor="nirmal-upscale-mode">
          <span>Processing mode</span>
          <select
            id="nirmal-upscale-mode"
            value={mode}
            onChange={(event) => onModeChange(event.currentTarget.value as UpscaleMode)}
          >
            <option value="upscale_only">Standalone upscaling</option>
            <option value="restore_only">Standalone demosaic (restore only)</option>
            <option value="restore_then_upscale">Restore + upscale{combinedModesSupported ? '' : ' (unavailable)'}</option>
            <option value="subtitle_only">Subtitles only</option>
            <option value="restore_only_and_subtitle">Standalone demosaic + subtitles</option>
            <option value="upscale_only_and_subtitle">Upscale + subtitles</option>
            <option value="restore_then_upscale_and_subtitle">Restore + upscale + subtitles{combinedModesSupported ? '' : ' (unavailable)'}</option>
            <option value="convert_only">Convert &amp; Compress</option>
            <option value="convert_and_subtitle">Convert &amp; Compress + Subtitles</option>
          </select>
        </label>
        {showUpscaleControls && (
          <label className="nirmal-upscale-field" htmlFor="nirmal-upscale-preset">
            <span>Quality preset</span>
            <select
              id="nirmal-upscale-preset"
              value={settings.quality_preset}
              onChange={(event) => update('quality_preset', event.currentTarget.value as QualityPreset)}
            >
              {Object.entries(PRESET_LABELS).map(([value, label]) => (
                <option key={value} value={value}>{label}</option>
              ))}
            </select>
          </label>
        )}
      </div>

      {showRestorationControls && (
        <div className="nirmal-upscale-grid" role="group" aria-label="Standalone demosaic and restoration engine settings">
          <label className="nirmal-upscale-field" htmlFor="nirmal-restoration-model">
            <span>Demosaic / restoration model</span>
            <select
              id="nirmal-restoration-model"
              value={restorationSettings.model_id}
              onChange={(event) => updateRestoration('model_id', event.currentTarget.value)}
            >
              <option value="kiyo-v4">kiyo-v4 — BasicVSR++ Fast Demosaic (~150 MB VRAM, Zero-Kukkiri)</option>
              <option value="kiyo-ltx-v1.2">kiyo-ltx-v1.2 — LTX-2.5 22B Cinema Demosaic (12 GB)</option>
            </select>
          </label>
          <label className="nirmal-upscale-field" htmlFor="nirmal-restoration-rescue">
            <span>Demosaic strategy</span>
            <select
              id="nirmal-restoration-rescue"
              value={restorationSettings.rescue_mode}
              onChange={(event) =>
                updateRestoration(
                  'rescue_mode',
                  event.currentTarget.value as RestorationSettingsSubset['rescue_mode'],
                )
              }
            >
              <option value="auto_guided">Auto Guided Re-Anchor (Mosaic + prior-demosaic rescue)</option>
              <option value="direct_diffusion">Direct Demosaic Diffusion</option>
              <option value="two_stage">Two-Stage Archival Rescue</option>
            </select>
          </label>
          <label className="nirmal-upscale-field" htmlFor="nirmal-restoration-sensitivity">
            <span>Mosaic detection sensitivity</span>
            <select
              id="nirmal-restoration-sensitivity"
              value={restorationSettings.sensitivity}
              onChange={(event) =>
                updateRestoration(
                  'sensitivity',
                  event.currentTarget.value as RestorationSettingsSubset['sensitivity'],
                )
              }
            >
              <option value="normal">Normal (balanced clean-frame skip bypass)</option>
              <option value="high">High (catch faint / fine mosaics)</option>
            </select>
          </label>
          <label className="nirmal-upscale-field" htmlFor="nirmal-restoration-quant">
            <span>VRAM quantization</span>
            <select
              id="nirmal-restoration-quant"
              value={restorationSettings.quantization}
              disabled={!isLtxRestoration}
              title={isLtxRestoration ? undefined : 'Applies only to the isolated kiyo-ltx-v1.2 worker.'}
              onChange={(event) =>
                updateRestoration(
                  'quantization',
                  event.currentTarget.value as RestorationSettingsSubset['quantization'],
                )
              }
            >
              <option value="auto">Auto (RTX 4070 FP8 / RTX 3060 INT8)</option>
              <option value="fp8">FP8 (Ada / 12 GB)</option>
              <option value="int8">INT8 (6 GB safe)</option>
              <option value="nf4">NF4 (Ultra-low VRAM)</option>
              <option value="none">FP16 / None</option>
            </select>
            <small className="nirmal-upscale-hint">
              {isLtxRestoration
                ? 'Applies to the isolated LTX-2.x worker memory profile.'
                : 'Applies only to the isolated LTX worker (disabled for native kiyo-v4).'}
            </small>
          </label>
          {isLtxRestoration && (
            <div
              className="nirmal-upscale-notice nirmal-upscale-notice-warning"
              role="note"
              style={{ gridColumn: '1 / -1' }}
            >
              <strong>Non-Commercial §2.2 · kiyo-ltx-v1.2</strong>
              <p>LTX-2.x weights are licensed for personal, non-commercial use only with machine-generated output disclosure. Switch to kiyo-v4 for unrestricted local fast demosaic.</p>
            </div>
          )}
        </div>
      )}

      {mode === 'subtitle_only' ? (
        <div className="nirmal-upscale-notice" role="note">
          <strong>Subtitle-only workflow</strong>
          <p>Auto-detect source language and generate English SRT subtitles from source audio. Existing subtitle streams are skipped without creating a job or output.</p>
        </div>
      ) : mode === 'restore_only_and_subtitle' ? (
        <div className="nirmal-upscale-notice" role="note">
          <strong>Standalone demosaic + subtitles</strong>
          <p>Runs RF-DETR mosaic scan → {restorationSettings.model_id} demosaic → verification → English SRT subtitle muxing (preserving existing subtitle streams).</p>
        </div>
      ) : mode === 'upscale_only_and_subtitle' ? (
        <div className="nirmal-upscale-notice" role="note">
          <strong>Upscale + subtitles</strong>
          <p>Runs 4× Spandrel upscaling + local Whisper English subtitles (skipping/preserving existing subtitle streams).</p>
        </div>
      ) : mode === 'restore_then_upscale_and_subtitle' ? (
        <div className="nirmal-upscale-notice nirmal-upscale-notice-warning" role="note">
          <strong>Restore + upscale + subtitles{combinedModesSupported ? '' : ' (unavailable)'}</strong>
          <p>Full pipeline: RF-DETR scan → {restorationSettings.model_id} demosaic → verify → 4× upscale → English subtitles.</p>
        </div>
      ) : mode === 'restore_only' ? (
        <div className="nirmal-upscale-notice" role="note">
          <strong>Standalone demosaic (restore only)</strong>
          <p>scan → demosaic ({restorationSettings.model_id}) → verify → output verify → assemble</p>
          <p>Clean non-mosaic frames pass through untouched via lossless skip bypass. No 4× upscaling is applied.</p>
        </div>
      ) : mode === 'upscale_only' ? (
        <div className="nirmal-upscale-notice" role="note">
          <strong>Standalone stage order</strong>
          <p>scan → restore → verify → upscale → output verify → assemble</p>
          <ul>
            <li><code>scan</code> skipped: standalone upscaling does not run mosaic detection.</li>
            <li><code>restore</code> and <code>verify</code> skipped: no restoration output was requested.</li>
          </ul>
        </div>
      ) : mode === 'convert_only' ? (
        <div className="nirmal-upscale-notice" role="note">
          <strong>Convert &amp; Compress</strong>
          <p>Perceptual codec conversion and compression using the local FFmpeg/NVENC runtime. No AI restoration or upscaling models are required.</p>
        </div>
      ) : mode === 'convert_and_subtitle' ? (
        <div className="nirmal-upscale-notice" role="note">
          <strong>Convert &amp; Compress + Subtitles</strong>
          <p>Runs perceptual video conversion and generates offline Faster-Whisper subtitles (preserving existing subtitle streams).</p>
        </div>
      ) : (
        <div className="nirmal-upscale-notice nirmal-upscale-notice-warning" role="note">
          <strong>Restore + upscale{combinedModesSupported ? '' : ' (unavailable)'}</strong>
          <p>scan → demosaic ({restorationSettings.model_id}) → verify → upscale → output verify → assemble</p>
          <p>Runs continuous-span demosaic restoration followed by 4× Spandrel upscaling.</p>
        </div>
      )}

      {showUpscaleControls && <>

      <div className="nirmal-upscale-grid">
        <label className="nirmal-upscale-field" htmlFor="nirmal-upscale-family">
          <span>Engine family</span>
          <select
            id="nirmal-upscale-family"
            value={settings.family}
            onChange={(event) => update('family', event.currentTarget.value as UpscaleFamily)}
          >
            {(Object.entries(FAMILY_LABELS) as [UpscaleFamily, string][]).map(([value, label]) => {
              const runnable = isFamilyRunnable(value);
              return (
                <option
                  key={value}
                  value={value}
                  disabled={!runnable && settings.family !== value}
                >
                  {runnable ? label : `${label} (no diffusion runtime)`}
                </option>
              );
            })}
          </select>
          {(!hasTemporalRuntime || !hasGenerativeRuntime) && (
            <small className="nirmal-upscale-hint">
              No diffusion runtime installed for unbacked temporal/generative families. Fast (Spandrel) models support 1.5×, 2×, and 4× scaling.
            </small>
          )}
        </label>
        <label className="nirmal-upscale-field" htmlFor="nirmal-upscale-model">
          <span>Model</span>
          <select
            id="nirmal-upscale-model"
            value={settings.model_id}
            onChange={(event) => update('model_id', event.currentTarget.value)}
          >
            <option value="auto">Auto — verified models in this family only</option>
            {settings.family === 'fast' && matchingModels.length === 0 && BUILTIN_FAST_MODELS.map((model) => (
              <option key={model.model_id} value={model.model_id}>
                {model.display_name} ({model.model_id})
              </option>
            ))}
            {matchingModels.map((model) => (
              <option key={model.model_id} value={model.model_id}>
                {model.display_name ?? model.model_id} · {model.verification_state}
              </option>
            ))}
          </select>
        </label>
        {settings.scale.kind === 'factor' && (
          <label className="nirmal-upscale-field" htmlFor="nirmal-upscale-scale-factor">
            <span>Scale factor</span>
            <select
              id="nirmal-upscale-scale-factor"
              value={settings.scale.value}
              onChange={(event) => update('scale', { kind: 'factor', value: Number(event.currentTarget.value) as 1.5 | 2.0 | 4.0 })}
            >
              <option value="1.5">1.5×</option>
              <option value="2">2×</option>
              <option value="4">4×</option>
            </select>
          </label>
        )}
        <label className="nirmal-upscale-field" htmlFor="nirmal-upscale-precision">
          <span>Precision</span>
          <select
            id="nirmal-upscale-precision"
            value={settings.precision ?? 'auto'}
            onChange={(event) => update('precision', event.currentTarget.value as 'auto' | 'fp16' | 'fp32')}
          >
            <option value="auto">Auto</option>
            <option value="fp16">FP16 (faster, lower VRAM)</option>
            <option value="fp32">FP32 (full precision)</option>
          </select>
        </label>
      </div>
      {familyLocked && (
        <div className="nirmal-upscale-notice nirmal-upscale-notice-warning" role="status">
          <span>
            The {PRESET_LABELS[settings.quality_preset]} preset typically uses {FAMILY_LABELS[familyForPreset]},
            but your {FAMILY_LABELS[settings.family]} family selection stays locked.
          </span>
          <button className="nirmal-upscale-button nirmal-upscale-button-small" type="button" onClick={() => update('family', familyForPreset)}>
            Switch family explicitly
          </button>
        </div>
      )}
      {!models?.length ? (
        <p className="nirmal-upscale-muted" role="status">No model descriptors are available. Specific models cannot be listed right now.</p>
      ) : matchingModels.length === 0 ? (
        <p className="nirmal-upscale-muted" role="status">No model descriptors are available for the selected family. The family will not be substituted.</p>
      ) : (
        <ul className="nirmal-upscale-model-notes" aria-label="Model verification and license state">
          {matchingModels.map((model) => (
            <li key={model.model_id}>
              <strong>{model.display_name ?? model.model_id}</strong>
              <span>Verification: {model.verification_state}</span>
              <span>License: {model.license_summary || 'Not reported'}</span>
            </li>
          ))}
        </ul>
      )}

      <details className="nirmal-upscale-advanced">
        <summary>Advanced settings</summary>
        <div className="nirmal-upscale-advanced-body">
          <fieldset className="nirmal-upscale-fieldset">
            <legend>Scale and target handling</legend>
            <label className="nirmal-upscale-field" htmlFor="nirmal-upscale-scale-kind">
              <span>Scale format</span>
              <select
                id="nirmal-upscale-scale-kind"
                value={settings.scale.kind}
                onChange={(event) => update('scale', event.currentTarget.value === 'target'
                  ? { kind: 'target', width: 1920, height: 1080 }
                  : { kind: 'factor', value: 2.0 })}
              >
                <option value="factor">Scale factor</option>
                <option value="target">Exact target size</option>
              </select>
            </label>
            {settings.scale.kind === 'factor' ? (
              <p className="nirmal-upscale-hint">
                Active scale factor: {settings.scale.value}× (adjustable in the main panel above).
              </p>
            ) : (
              <div className="nirmal-upscale-grid">
                <label className="nirmal-upscale-field" htmlFor="nirmal-upscale-target-width">
                  <span>Target width (px)</span>
                  <input id="nirmal-upscale-target-width" type="number" min="1" step="1" value={settings.scale.width} onChange={(event) => updateTargetDimension('width', event)} />
                </label>
                <label className="nirmal-upscale-field" htmlFor="nirmal-upscale-target-height">
                  <span>Target height (px)</span>
                  <input id="nirmal-upscale-target-height" type="number" min="1" step="1" value={settings.scale.height} onChange={(event) => updateTargetDimension('height', event)} />
                </label>
              </div>
            )}
            <label className="nirmal-upscale-field" htmlFor="nirmal-upscale-target-policy">
              <span>Target policy</span>
              <select id="nirmal-upscale-target-policy" value={settings.target_policy} onChange={(event) => update('target_policy', event.currentTarget.value as UpscaleSettings['target_policy'])}>
                <option value="preserve_aspect">Preserve aspect ratio</option>
                <option value="crop">Crop</option>
                <option value="pad">Fit with padding</option>
              </select>
            </label>
            <p className="nirmal-upscale-hint">Crop and padding are explicit choices; neither is applied silently.</p>
          </fieldset>

          <fieldset className="nirmal-upscale-fieldset">
            <legend>Temporal and detail behavior</legend>
            <label className="nirmal-upscale-field" htmlFor="nirmal-upscale-temporal">
              <span>Temporal stability</span>
              <select id="nirmal-upscale-temporal" value={settings.temporal_stability} onChange={(event) => update('temporal_stability', event.currentTarget.value as UpscaleSettings['temporal_stability'])}>
                <option value="native">Native</option>
                <option value="off">Off</option>
                <option value="flow_confidence">Flow confidence</option>
              </select>
            </label>
            {settings.temporal_stability === 'flow_confidence' && <p className="nirmal-upscale-hint">Flow confidence requires a tested adapter for the selected model.</p>}
            <label className="nirmal-upscale-field" htmlFor="nirmal-upscale-detail">
              <span>Detail synthesis</span>
              <select id="nirmal-upscale-detail" value={settings.detail_synthesis} onChange={(event) => update('detail_synthesis', event.currentTarget.value as UpscaleSettings['detail_synthesis'])}>
                <option value="conservative">Conservative</option>
                <option value="balanced">Balanced</option>
                <option value="high">High</option>
              </select>
            </label>
            {(settings.family === 'generative' || settings.quality_preset === 'detail') && (
              <p className="nirmal-upscale-notice nirmal-upscale-notice-warning" role="note">
                Detail synthesis may alter faces, texture, text, or small objects. It does not promise pixel-faithful output.
              </p>
            )}
          </fieldset>

          <fieldset className="nirmal-upscale-fieldset">
            <legend>Device and tiling</legend>
            <label className="nirmal-upscale-field" htmlFor="nirmal-upscale-device-policy">
              <span>Device policy</span>
              <select id="nirmal-upscale-device-policy" value={settings.device_policy} onChange={(event) => update('device_policy', event.currentTarget.value as UpscaleSettings['device_policy'])}>
                <option value="auto">Automatic</option>
                <option value="explicit">Explicit devices</option>
              </select>
            </label>
            {settings.device_policy === 'explicit' && (
              <label className="nirmal-upscale-field" htmlFor="nirmal-upscale-device-ids">
                <span>Device IDs (comma separated)</span>
                <input
                  id="nirmal-upscale-device-ids"
                  value={deviceIds}
                  onChange={(event) => update('device_ids', [...new Set(event.currentTarget.value.split(',').map((id) => id.trim()).filter(Boolean))])}
                  placeholder="device-id-1, device-id-2"
                />
                {settings.device_ids.length === 0 && <small className="nirmal-upscale-error-text">Explicit device policy requires at least one unique device ID.</small>}
              </label>
            )}
            <div className="nirmal-upscale-grid">
              <label className="nirmal-upscale-field" htmlFor="nirmal-upscale-tile-size">
                <span>Tile size</span>
                <input id="nirmal-upscale-tile-size" type="number" min="1" step="1" value={settings.tile_size ?? ''} onChange={(event) => update('tile_size', parseOptionalPositiveInteger(event.currentTarget.value))} />
              </label>
              <label className="nirmal-upscale-field" htmlFor="nirmal-upscale-tile-overlap">
                <span>Tile overlap</span>
                <input id="nirmal-upscale-tile-overlap" type="number" min="1" step="1" value={settings.tile_overlap ?? ''} onChange={(event) => update('tile_overlap', parseOptionalPositiveInteger(event.currentTarget.value))} />
              </label>
            </div>
            <p className={tilePairInvalid ? 'nirmal-upscale-error-text' : 'nirmal-upscale-hint'} role={tilePairInvalid ? 'alert' : undefined}>
              Set both to positive integers or leave both blank for engine defaults.
            </p>
          </fieldset>

          <fieldset className="nirmal-upscale-fieldset">
            <legend>Segmentation</legend>
            <label className="nirmal-upscale-field" htmlFor="nirmal-upscale-segmentation">
              <span>Split long inputs</span>
              <select id="nirmal-upscale-segmentation" value={settings.segmentation.enabled} onChange={(event) => update('segmentation', { ...settings.segmentation, enabled: event.currentTarget.value as UpscaleSettings['segmentation']['enabled'] })}>
                <option value="auto">Automatic over target duration</option>
                <option value="true">Always</option>
                <option value="false">Never</option>
              </select>
            </label>
            <div className="nirmal-upscale-grid">
              <label className="nirmal-upscale-field" htmlFor="nirmal-upscale-part-duration">
                <span>Target part duration (seconds)</span>
                <input type="number" id="nirmal-upscale-part-duration" min="60" max="1800" step="1" value={settings.segmentation.target_part_duration_seconds} onChange={(event) => {
                  const value = parseOptionalPositiveInteger(event.currentTarget.value);
                  if (value !== null && value >= 60 && value <= 1800) update('segmentation', { ...settings.segmentation, target_part_duration_seconds: value });
                }} />
              </label>
              <label className="nirmal-upscale-field" htmlFor="nirmal-upscale-cut-tolerance">
                <span>Cut snap tolerance (seconds)</span>
                <input type="number" id="nirmal-upscale-cut-tolerance" min="0" max="60" step="1" value={settings.segmentation.hard_cut_snap_tolerance_seconds} onChange={(event) => {
                  const value = Number(event.currentTarget.value);
                  if (Number.isInteger(value) && value >= 0 && value <= 60) update('segmentation', { ...settings.segmentation, hard_cut_snap_tolerance_seconds: value });
                }} />
              </label>
            </div>
            <label className="nirmal-upscale-checkbox">
              <input type="checkbox" checked={settings.segmentation.keep_parts} onChange={(event) => update('segmentation', { ...settings.segmentation, keep_parts: event.currentTarget.checked })} />
              Retain verified parts after final output verification
            </label>
          </fieldset>
        </div>
      </details>
      </>}
    </section>
  );
}
