import { AnimatePresence, motion, useReducedMotion } from 'framer-motion';
import { useId, useState } from 'react';
import type {
  BackendAvailability,
  DetailSynthesis,
  DevicePolicy,
  ModelDescriptorView,
  QualityPreset,
  SegmentationMode,
  StageKey,
  TargetPolicy,
  TemporalStability,
  UpscaleFamily,
  UpscaleMode,
  UpscaleScaleFactor,
  UpscaleSettings,
} from './types.ts';
import { PRESET_FAMILY_MAP, STAGE_ORDER } from './types.ts';
import './upscale.css';

export type PresetModePanelProps = {
  mode: UpscaleMode;
  onModeChange: (mode: UpscaleMode) => void;
  settings: UpscaleSettings;
  onSettingsChange: (next: UpscaleSettings) => void;
  models?: ModelDescriptorView[];
  modelsStatus?: 'idle' | 'loading' | 'available' | 'unavailable';
  backend?: BackendAvailability;
  hasRestorationSettings?: boolean;
  restorationProfileId?: string | null;
  defaultAdvancedOpen?: boolean;
  disabled?: boolean;
};

const MODE_OPTIONS: Array<{ value: UpscaleMode; title: string; badge: string; desc: string }> = [
  {
    value: 'restore_only',
    title: 'Demosaic only',
    badge: 'restore_only',
    desc: 'Restore/demosaic only with upscale: null. Keeps source dimensions with segmented parts and graceful Stop.',
  },
  {
    value: 'upscale_only',
    title: 'Upscale only',
    badge: 'upscale_only',
    desc: 'Upscale ordinary video without mosaic detection or restoration.',
  },
  {
    value: 'restore_then_upscale',
    title: 'Demosaic + Upscale',
    badge: 'restore_then_upscale',
    desc: 'Run Nirmal restoration stages first, verify spans, then upscale the combined sequence.',
  },
];

const PRESET_OPTIONS: Array<{ value: QualityPreset; title: string; desc: string }> = [
  {
    value: 'fast',
    title: 'Fast',
    desc: 'Suggests fast single-frame models for short jobs and quick previews.',
  },
  {
    value: 'balanced',
    title: 'Balanced',
    desc: 'Default for full-length video. Suggests temporal models with lower alteration risk.',
  },
  {
    value: 'detail',
    title: 'Detail',
    desc: 'Suggests generative detail models that may synthesize texture and alter source details.',
  },
];

const FAMILY_LABELS: Record<UpscaleFamily, string> = {
  fast: 'Fast (single-frame)',
  temporal: 'Temporal (video-native)',
  generative: 'Generative detail',
};

const SCALE_FACTORS: UpscaleScaleFactor[] = [1.5, 2.0, 4.0];

const RESTORATION_STAGES: ReadonlySet<StageKey> = new Set(['scan', 'restore', 'verify']);

function parseDeviceIds(raw: string): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const token of raw.split(/[\s,]+/)) {
    const trimmed = token.trim();
    if (!trimmed || seen.has(trimmed)) continue;
    seen.add(trimmed);
    out.push(trimmed);
  }
  return out;
}

function parseNullablePositiveInt(raw: string): { value: number | null; valid: boolean } {
  const trimmed = raw.trim();
    if (trimmed === '') return { value: null, valid: true };
  if (!/^\d+$/.test(trimmed)) return { value: null, valid: false };
  const parsed = Number.parseInt(trimmed, 10);
  if (!Number.isSafeInteger(parsed) || parsed <= 0) return { value: null, valid: false };
  return { value: parsed, valid: true };
}

function parseBoundedInt(
  raw: string,
  min: number,
  max: number,
): { value: number | null; valid: boolean } {
  const trimmed = raw.trim();
  if (!/^\d+$/.test(trimmed)) return { value: null, valid: false };
  const parsed = Number.parseInt(trimmed, 10);
  if (!Number.isSafeInteger(parsed) || parsed < min || parsed > max) {
    return { value: null, valid: false };
  }
  return { value: parsed, valid: true };
}

export function PresetModePanel({
  mode,
  onModeChange,
  settings,
  onSettingsChange,
  models = [],
  modelsStatus,
  backend,
  hasRestorationSettings = false,
  restorationProfileId = null,
  defaultAdvancedOpen = false,
  disabled = false,
}: PresetModePanelProps) {
  const baseId = useId();
  const prefersReducedMotion = useReducedMotion();
  const [advancedOpen, setAdvancedOpen] = useState(defaultAdvancedOpen);

  // Local text drafts so users can type cleanly before/while values validate
  const [deviceDraft, setDeviceDraft] = useState(() => settings.device_ids.join(', '));
  const [tileSizeDraft, setTileSizeDraft] = useState(() =>
    settings.tile_size === null ? '' : String(settings.tile_size),
  );
  const [tileOverlapDraft, setTileOverlapDraft] = useState(() =>
    settings.tile_overlap === null ? '' : String(settings.tile_overlap),
  );
  const [targetWidthDraft, setTargetWidthDraft] = useState(() =>
    settings.scale.kind === 'target' ? String(settings.scale.width) : '1920',
  );
  const [targetHeightDraft, setTargetHeightDraft] = useState(() =>
    settings.scale.kind === 'target' ? String(settings.scale.height) : '1080',
  );

  const suggestedFamily = PRESET_FAMILY_MAP[settings.quality_preset];
  const familyDiffersFromPreset = settings.family !== suggestedFamily;

  // Strictly filter registry models to the currently selected family — never cross-family
  const familyModels = models.filter((m) => m.family === settings.family);
  const selectedModel =
    settings.model_id === 'auto'
      ? null
      : familyModels.find((m) => m.model_id === settings.model_id) ?? null;

  const registryUnavailable =
    modelsStatus === 'unavailable' ||
    (backend !== undefined && !backend.connected && models.length === 0);

  const tileSizeParsed = parseNullablePositiveInt(tileSizeDraft);
  const tileOverlapParsed = parseNullablePositiveInt(tileOverlapDraft);
  const tileMismatch =
    (tileSizeParsed.value === null) !== (tileOverlapParsed.value === null) ||
    !tileSizeParsed.valid ||
    !tileOverlapParsed.valid;
  const tileOverlapTooLarge =
    !tileMismatch &&
    tileSizeParsed.value !== null &&
    tileOverlapParsed.value !== null &&
    tileOverlapParsed.value >= tileSizeParsed.value;

  const showGenerativeWarning =
    settings.family === 'generative' || settings.quality_preset === 'detail';

  const handlePresetChange = (preset: QualityPreset) => {
    // Never silently switch family when changing preset
    onSettingsChange({
      ...settings,
      quality_preset: preset,
    });
  };

  const handleFamilyChange = (family: UpscaleFamily) => {
    const keepCurrentModel =
      settings.model_id === 'auto' ||
      models.some((m) => m.family === family && m.model_id === settings.model_id);
    onSettingsChange({
      ...settings,
      family,
      model_id: keepCurrentModel ? settings.model_id : 'auto',
    });
  };

  const handleScaleModeChange = (kind: 'factor' | 'target') => {
    if (kind === settings.scale.kind) return;
    if (kind === 'factor') {
      onSettingsChange({ ...settings, scale: { kind: 'factor', value: 2.0 } });
      return;
    }
    const w = parseNullablePositiveInt(targetWidthDraft).value ?? 1920;
    const h = parseNullablePositiveInt(targetHeightDraft).value ?? 1080;
    setTargetWidthDraft(String(w));
    setTargetHeightDraft(String(h));
    onSettingsChange({ ...settings, scale: { kind: 'target', width: w, height: h } });
  };

  const handleTargetDimensionChange = (axis: 'width' | 'height', raw: string) => {
    if (axis === 'width') setTargetWidthDraft(raw);
    else setTargetHeightDraft(raw);
    const w = parseNullablePositiveInt(axis === 'width' ? raw : targetWidthDraft);
    const h = parseNullablePositiveInt(axis === 'height' ? raw : targetHeightDraft);
    if (w.valid && w.value !== null && h.valid && h.value !== null) {
      onSettingsChange({
        ...settings,
        scale: { kind: 'target', width: w.value, height: h.value },
      });
    }
  };

  const handleTileChange = (field: 'tile_size' | 'tile_overlap', raw: string) => {
    if (field === 'tile_size') setTileSizeDraft(raw);
    else setTileOverlapDraft(raw);

    const nextSize = parseNullablePositiveInt(field === 'tile_size' ? raw : tileSizeDraft);
    const nextOverlap = parseNullablePositiveInt(
      field === 'tile_overlap' ? raw : tileOverlapDraft,
    );

    if (nextSize.valid && nextOverlap.valid) {
      if (nextSize.value === null && nextOverlap.value === null) {
        onSettingsChange({ ...settings, tile_size: null, tile_overlap: null });
      } else if (nextSize.value !== null && nextOverlap.value !== null) {
        onSettingsChange({
          ...settings,
          tile_size: nextSize.value,
          tile_overlap: nextOverlap.value,
        });
      }
    }
  };

  const handleDevicePolicyChange = (policy: DevicePolicy) => {
    onSettingsChange({
      ...settings,
      device_policy: policy,
      device_ids: policy === 'auto' ? [] : parseDeviceIds(deviceDraft),
    });
  };

  const handleDeviceDraftChange = (raw: string) => {
    setDeviceDraft(raw);
    onSettingsChange({
      ...settings,
      device_ids: parseDeviceIds(raw),
    });
  };

  const targetWidthValid = parseNullablePositiveInt(targetWidthDraft);
  const targetHeightValid = parseNullablePositiveInt(targetHeightDraft);

  return (
    <section className="nirmal-upscale-card" aria-labelledby={`${baseId}-heading`}>
      <header className="nirmal-upscale-card-header">
        <div>
          <p className="nirmal-upscale-eyebrow">API v2 Workflow &amp; Engine</p>
          <h2 id={`${baseId}-heading`} className="nirmal-upscale-title">
            Mode, Preset &amp; Model Settings
          </h2>
          <p className="nirmal-upscale-subtitle">
            Strict RFC v2 upscaler configuration. Family switches are always explicit.
          </p>
        </div>
        <span className="nirmal-upscale-badge">
          {mode === 'restore_only' ? 'upscale: null' : `family: ${settings.family}`}
        </span>
      </header>

      <div className="nirmal-upscale-card-body">
        {/* Workflow mode selector */}
        <div className="nirmal-upscale-section">
          <div className="nirmal-upscale-label-row">
            <span id={`${baseId}-mode-label`} className="nirmal-upscale-label">
              Batch Pipeline Mode
            </span>
            <span className="nirmal-upscale-help">
              Every file in one batch inherits that batch&apos;s mode.
            </span>
          </div>
          <div
            className="nirmal-upscale-choice-grid nirmal-upscale-choice-grid-3"
            role="group"
            aria-labelledby={`${baseId}-mode-label`}
          >
            {MODE_OPTIONS.map((opt) => (
              <button
                key={opt.value}
                type="button"
                className="nirmal-upscale-choice"
                aria-pressed={mode === opt.value}
                disabled={disabled}
                onClick={() => onModeChange(opt.value)}
              >
                <span className="nirmal-upscale-choice-title">
                  <span>{opt.title}</span>
                  <span className="nirmal-upscale-mono nirmal-upscale-help">{opt.badge}</span>
                </span>
                <span className="nirmal-upscale-choice-desc">{opt.desc}</span>
              </button>
            ))}
          </div>

          <ol className="nirmal-upscale-stage-strip" aria-label="Persisted stage order">
            {STAGE_ORDER.map((stage, idx) => {
              const skipped =
                (mode === 'upscale_only' && RESTORATION_STAGES.has(stage)) ||
                (mode === 'restore_only' && stage === 'upscale');
              return (
                <li key={stage} className="nirmal-upscale-stage-item">
                  <span
                    className={`nirmal-upscale-stage-pill${
                      skipped ? ' nirmal-upscale-stage-pill-skipped' : ''
                    }`}
                    title={
                      skipped
                        ? `Skipped in ${mode} mode with recorded reason`
                        : `Persisted stage: ${stage}`
                    }
                  >
                    {stage}
                    {skipped && <span className="nirmal-upscale-sr-only"> (skipped)</span>}
                  </span>
                  {idx < STAGE_ORDER.length - 1 && (
                    <span className="nirmal-upscale-stage-arrow" aria-hidden="true">
                      →
                    </span>
                  )}
                </li>
              );
            })}
          </ol>

          {mode === 'upscale_only' ? (
            <p className="nirmal-upscale-help">
              Persisted stage order runs <code className="nirmal-upscale-mono">upscale → output_verify → assemble</code>.
              Stages <code className="nirmal-upscale-mono">scan</code>,{' '}
              <code className="nirmal-upscale-mono">restore</code>, and{' '}
              <code className="nirmal-upscale-mono">verify</code> are recorded as{' '}
              <strong>skipped</strong> with reason:{' '}
              <em>&ldquo;Upscale only mode — restoration not requested.&rdquo;</em>
              {' '}Stage or submit another batch to run a different mode without affecting this batch.
            </p>
          ) : mode === 'restore_only' ? (
            <div className="nirmal-upscale-callout nirmal-upscale-callout-warning" role="status">
              <span className="nirmal-upscale-callout-title">
                Demosaic only (upscale: null) — restoration subset required
              </span>
              <span>
                <code className="nirmal-upscale-mono">restore_only</code> runs{' '}
                <code className="nirmal-upscale-mono">scan → restore → verify → output_verify → assemble</code>,
                records <code className="nirmal-upscale-mono">upscale</code> as{' '}
                <strong>skipped</strong>, keeps source spatial dimensions, and sends{' '}
                <code className="nirmal-upscale-mono">upscale: null</code>. It uses the same
                durable ~5-minute part plan, ready-part links, and graceful Stop behavior.
                {hasRestorationSettings || restorationProfileId ? (
                  <>
                    {' '}
                    Current snapshot:{' '}
                    <code className="nirmal-upscale-mono">
                      {restorationProfileId ?? 'restoration_settings provided'}
                    </code>
                    .
                  </>
                ) : (
                  <> No restoration profile or subset is currently attached.</>
                )}
              </span>
            </div>
          ) : (
            <div className="nirmal-upscale-callout nirmal-upscale-callout-warning" role="status">
              <span className="nirmal-upscale-callout-title">
                Restoration subset required before submission
              </span>
              <span>
                <code className="nirmal-upscale-mono">restore_then_upscale</code> runs restoration
                stages first (failed restored spans cannot enter upscale) and requires a strict v1
                restoration settings subset or saved profile snapshot when creating a batch.
                {hasRestorationSettings || restorationProfileId ? (
                  <>
                    {' '}
                    Current snapshot:{' '}
                    <code className="nirmal-upscale-mono">
                      {restorationProfileId ?? 'restoration_settings provided'}
                    </code>
                    .
                  </>
                ) : (
                  <> No restoration profile or subset is currently attached.</>
                )}
              </span>
            </div>
          )}
        </div>

        {mode !== 'restore_only' && (
          <>
            {/* Quality preset selector */}
            <div className="nirmal-upscale-section">
          <div className="nirmal-upscale-label-row">
            <span id={`${baseId}-preset-label`} className="nirmal-upscale-label">
              Quality Preset
            </span>
            <span className="nirmal-upscale-help">
              Default for full-length video: <strong>balanced</strong>
            </span>
          </div>
          <div
            className="nirmal-upscale-choice-grid nirmal-upscale-choice-grid-3"
            role="group"
            aria-labelledby={`${baseId}-preset-label`}
          >
            {PRESET_OPTIONS.map((opt) => (
              <button
                key={opt.value}
                type="button"
                className="nirmal-upscale-choice"
                aria-pressed={settings.quality_preset === opt.value}
                disabled={disabled}
                onClick={() => handlePresetChange(opt.value)}
              >
                <span className="nirmal-upscale-choice-title">
                  <span>{opt.title}</span>
                  <span className="nirmal-upscale-mono nirmal-upscale-help">
                    {PRESET_FAMILY_MAP[opt.value]}
                  </span>
                </span>
                <span className="nirmal-upscale-choice-desc">{opt.desc}</span>
              </button>
            ))}
          </div>

          <p className="nirmal-upscale-help">
            Changing the preset updates <code className="nirmal-upscale-mono">quality_preset</code>{' '}
            only and never silently switches <code className="nirmal-upscale-mono">family</code>.
          </p>

          {familyDiffersFromPreset && (
            <div className="nirmal-upscale-callout" aria-live="polite">
              <div className="nirmal-upscale-callout-row">
                <span>
                  Family stays locked to{' '}
                  <strong className="nirmal-upscale-mono">{settings.family}</strong>. Suggested
                  family for the <strong>{settings.quality_preset}</strong> preset is{' '}
                  <strong className="nirmal-upscale-mono">{suggestedFamily}</strong>.
                </span>
                <button
                  type="button"
                  className="nirmal-upscale-btn nirmal-upscale-btn-sm"
                  disabled={disabled}
                  onClick={() => handleFamilyChange(suggestedFamily)}
                >
                  Switch family to {suggestedFamily}
                </button>
              </div>
            </div>
          )}

          {showGenerativeWarning && (
            <div className="nirmal-upscale-callout nirmal-upscale-callout-warning" role="note">
              <span className="nirmal-upscale-callout-title">
                Detail synthesis caveat
              </span>
              <span>
                Generative or high-detail synthesis may alter faces, texture, text, or small
                objects. Output is not guaranteed to be pixel-faithful to the source.
              </span>
            </div>
          )}
        </div>

        {/* Advanced settings collapsible */}
        <div className="nirmal-upscale-section">
          <button
            type="button"
            className="nirmal-upscale-btn-toggle"
            aria-expanded={advancedOpen}
            aria-controls={`${baseId}-advanced`}
            onClick={() => setAdvancedOpen((open) => !open)}
          >
            <span>Advanced Engine Settings</span>
            <span className="nirmal-upscale-mono nirmal-upscale-help">
              {advancedOpen ? 'Hide' : 'Show'} · {settings.scale.kind === 'factor'
                ? `${settings.scale.value}×`
                : `${settings.scale.width}×${settings.scale.height}`}{' '}
              · {settings.model_id}
            </span>
          </button>

          <AnimatePresence initial={false}>
            {advancedOpen && (
              <motion.div
                id={`${baseId}-advanced`}
                className="nirmal-upscale-advanced-body"
                initial={prefersReducedMotion ? false : { opacity: 0, y: -6 }}
                animate={{ opacity: 1, y: 0 }}
                exit={prefersReducedMotion ? undefined : { opacity: 0, y: -6 }}
                transition={{ duration: prefersReducedMotion ? 0 : 0.16 }}
              >
                {/* Family + Model */}
                <div className="nirmal-upscale-grid-2">
                  <div>
                    <label htmlFor={`${baseId}-family`} className="nirmal-upscale-field-label">
                      Engine Family
                    </label>
                    <select
                      id={`${baseId}-family`}
                      className="nirmal-upscale-select"
                      value={settings.family}
                      disabled={disabled}
                      onChange={(e) => handleFamilyChange(e.target.value as UpscaleFamily)}
                    >
                      {(Object.keys(FAMILY_LABELS) as UpscaleFamily[]).map((fam) => (
                        <option key={fam} value={fam}>
                          {FAMILY_LABELS[fam]}
                        </option>
                      ))}
                    </select>
                    <p className="nirmal-upscale-help" style={{ marginTop: 6 }}>
                      Switching families resets non-matching model IDs back to{' '}
                      <code className="nirmal-upscale-mono">auto</code>.
                    </p>
                  </div>

                  <div>
                    <label htmlFor={`${baseId}-model`} className="nirmal-upscale-field-label">
                      Model ID ({settings.family} family only)
                    </label>
                    <select
                      id={`${baseId}-model`}
                      className="nirmal-upscale-select"
                      value={settings.model_id}
                      disabled={disabled}
                      onChange={(e) =>
                        onSettingsChange({ ...settings, model_id: e.target.value })
                      }
                    >
                      <option value="auto">auto (verified in {settings.family} family)</option>
                      {familyModels.map((model) => (
                        <option key={model.model_id} value={model.model_id}>
                          {model.display_name ? `${model.display_name} (${model.model_id})` : model.model_id}
                          {` — ${model.verification_state}`}
                        </option>
                      ))}
                      {settings.model_id !== 'auto' &&
                        !familyModels.some((m) => m.model_id === settings.model_id) && (
                          <option value={settings.model_id}>
                            {settings.model_id} (not in current registry)
                          </option>
                        )}
                    </select>

                    {settings.model_id === 'auto' ? (
                      <p className="nirmal-upscale-help" style={{ marginTop: 6 }}>
                        <code className="nirmal-upscale-mono">auto</code> selects only registered,
                        verified, benchmarked models inside the requested family/preset and returns
                        its choice and reason.
                      </p>
                    ) : null}

                    {registryUnavailable ? (
                      <p className="nirmal-upscale-field-error" role="status">
                        Model registry unavailable — core backend not connected.
                      </p>
                    ) : familyModels.length === 0 ? (
                      <p className="nirmal-upscale-help" style={{ marginTop: 6 }}>
                        {modelsStatus === 'loading'
                          ? 'Loading model registry…'
                          : `No registered models returned for the ${settings.family} family.`}
                      </p>
                    ) : null}

                    {selectedModel && (
                      <div className="nirmal-upscale-model-meta">
                        <span
                          className={`nirmal-upscale-badge ${
                            selectedModel.verification_state === 'verified'
                              ? 'nirmal-upscale-badge-ready'
                              : 'nirmal-upscale-badge-warning'
                          }`}
                        >
                          {selectedModel.verification_state}
                        </span>
                        {selectedModel.compatible === false && (
                          <span className="nirmal-upscale-badge nirmal-upscale-badge-blocked">
                            incompatible
                          </span>
                        )}
                        <span>
                          License:{' '}
                          <strong className="nirmal-upscale-mono">
                            {selectedModel.license_summary ?? 'unverified / missing'}
                          </strong>
                        </span>
                        {selectedModel.notes && <span>{selectedModel.notes}</span>}
                      </div>
                    )}
                  </div>
                </div>

                {/* Scale + Target Policy */}
                <div className="nirmal-upscale-grid-2">
                  <div>
                    <span className="nirmal-upscale-field-label" id={`${baseId}-scale-label`}>
                      Output Scale
                    </span>
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                      <div
                        className="nirmal-upscale-segmented"
                        role="group"
                        aria-labelledby={`${baseId}-scale-label`}
                      >
                        <button
                          type="button"
                          className="nirmal-upscale-seg-btn"
                          aria-pressed={settings.scale.kind === 'factor'}
                          disabled={disabled}
                          onClick={() => handleScaleModeChange('factor')}
                        >
                          Factor
                        </button>
                        <button
                          type="button"
                          className="nirmal-upscale-seg-btn"
                          aria-pressed={settings.scale.kind === 'target'}
                          disabled={disabled}
                          onClick={() => handleScaleModeChange('target')}
                        >
                          Exact Target
                        </button>
                      </div>

                      {settings.scale.kind === 'factor' ? (
                        <div className="nirmal-upscale-segmented" role="group" aria-label="Scale factor">
                          {SCALE_FACTORS.map((factor) => (
                            <button
                              key={factor}
                              type="button"
                              className="nirmal-upscale-seg-btn"
                              aria-pressed={
                                settings.scale.kind === 'factor' &&
                                settings.scale.value === factor
                              }
                              disabled={disabled}
                              onClick={() =>
                                onSettingsChange({
                                  ...settings,
                                  scale: { kind: 'factor', value: factor },
                                })
                              }
                            >
                              {factor === 2.0 ? '2×' : factor === 4.0 ? '4×' : '1.5×'}
                            </button>
                          ))}
                        </div>
                      ) : (
                        <div className="nirmal-upscale-grid-2">
                          <div>
                            <label
                              htmlFor={`${baseId}-target-w`}
                              className="nirmal-upscale-field-label"
                            >
                              Target Width (px)
                            </label>
                            <input
                              id={`${baseId}-target-w`}
                              type="text"
                              inputMode="numeric"
                              className="nirmal-upscale-input nirmal-upscale-mono"
                              value={targetWidthDraft}
                              disabled={disabled}
                              onChange={(e) =>
                                handleTargetDimensionChange('width', e.target.value)
                              }
                            />
                            {(!targetWidthValid.valid || targetWidthValid.value === null) && (
                              <p className="nirmal-upscale-field-error">Enter a positive integer.</p>
                            )}
                          </div>
                          <div>
                            <label
                              htmlFor={`${baseId}-target-h`}
                              className="nirmal-upscale-field-label"
                            >
                              Target Height (px)
                            </label>
                            <input
                              id={`${baseId}-target-h`}
                              type="text"
                              inputMode="numeric"
                              className="nirmal-upscale-input nirmal-upscale-mono"
                              value={targetHeightDraft}
                              disabled={disabled}
                              onChange={(e) =>
                                handleTargetDimensionChange('height', e.target.value)
                              }
                            />
                            {(!targetHeightValid.valid || targetHeightValid.value === null) && (
                              <p className="nirmal-upscale-field-error">Enter a positive integer.</p>
                            )}
                          </div>
                        </div>
                      )}
                    </div>
                  </div>

                  <div>
                    <label
                      htmlFor={`${baseId}-target-policy`}
                      className="nirmal-upscale-field-label"
                    >
                      Target Geometry Policy
                    </label>
                    <select
                      id={`${baseId}-target-policy`}
                      className="nirmal-upscale-select"
                      value={settings.target_policy}
                      disabled={disabled}
                      onChange={(e) =>
                        onSettingsChange({
                          ...settings,
                          target_policy: e.target.value as TargetPolicy,
                        })
                      }
                    >
                      <option value="preserve_aspect">preserve_aspect (default)</option>
                      <option value="crop">crop (explicit)</option>
                      <option value="pad">pad (explicit)</option>
                    </select>
                    <p className="nirmal-upscale-help" style={{ marginTop: 6 }}>
                      <code className="nirmal-upscale-mono">crop</code> and{' '}
                      <code className="nirmal-upscale-mono">pad</code> are explicit choices and are
                      never applied silently.
                    </p>
                  </div>
                </div>

                {/* Temporal Stability + Detail Synthesis */}
                <div className="nirmal-upscale-grid-2">
                  <div>
                    <label htmlFor={`${baseId}-temporal`} className="nirmal-upscale-field-label">
                      Temporal Stability
                    </label>
                    <select
                      id={`${baseId}-temporal`}
                      className="nirmal-upscale-select"
                      value={settings.temporal_stability}
                      disabled={disabled}
                      onChange={(e) =>
                        onSettingsChange({
                          ...settings,
                          temporal_stability: e.target.value as TemporalStability,
                        })
                      }
                    >
                      <option value="native">native (default)</option>
                      <option value="off">off</option>
                      <option value="flow_confidence">flow_confidence (requires tested adapter)</option>
                    </select>
                    <p className="nirmal-upscale-help" style={{ marginTop: 6 }}>
                      <code className="nirmal-upscale-mono">flow_confidence</code> is accepted only
                      for engines with a tested adapter.
                    </p>
                  </div>

                  <div>
                    <label htmlFor={`${baseId}-detail`} className="nirmal-upscale-field-label">
                      Detail Synthesis
                    </label>
                    <select
                      id={`${baseId}-detail`}
                      className="nirmal-upscale-select"
                      value={settings.detail_synthesis}
                      disabled={disabled}
                      onChange={(e) =>
                        onSettingsChange({
                          ...settings,
                          detail_synthesis: e.target.value as DetailSynthesis,
                        })
                      }
                    >
                      <option value="conservative">conservative</option>
                      <option value="balanced">balanced (default)</option>
                      <option value="high">high</option>
                    </select>
                    <p className="nirmal-upscale-help" style={{ marginTop: 6 }}>
                      Engines may reject unsupported synthesis levels during preflight.
                    </p>
                  </div>
                </div>

                {/* Device policy + Tile settings */}
                <div className="nirmal-upscale-grid-2">
                  <div>
                    <label
                      htmlFor={`${baseId}-device-policy`}
                      className="nirmal-upscale-field-label"
                    >
                      Device Policy
                    </label>
                    <select
                      id={`${baseId}-device-policy`}
                      className="nirmal-upscale-select"
                      value={settings.device_policy}
                      disabled={disabled}
                      onChange={(e) => handleDevicePolicyChange(e.target.value as DevicePolicy)}
                    >
                      <option value="auto">auto</option>
                      <option value="explicit">explicit</option>
                    </select>

                    {settings.device_policy === 'explicit' && (
                      <div style={{ marginTop: 10 }}>
                        <label
                          htmlFor={`${baseId}-device-ids`}
                          className="nirmal-upscale-field-label"
                        >
                          Explicit Device IDs (unique, comma-separated)
                        </label>
                        <input
                          id={`${baseId}-device-ids`}
                          type="text"
                          className="nirmal-upscale-input nirmal-upscale-mono"
                          placeholder="e.g. cuda:0, cuda:1"
                          value={deviceDraft}
                          disabled={disabled}
                          onChange={(e) => handleDeviceDraftChange(e.target.value)}
                        />
                        {settings.device_ids.length === 0 ? (
                          <p className="nirmal-upscale-field-error">
                            Explicit device policy requires at least one valid capability ID.
                          </p>
                        ) : (
                          <p className="nirmal-upscale-help" style={{ marginTop: 6 }}>
                            Selected ({settings.device_ids.length}):{' '}
                            <code className="nirmal-upscale-mono">
                              {settings.device_ids.join(', ')}
                            </code>
                          </p>
                        )}
                      </div>
                    )}
                  </div>

                  <div>
                    <span className="nirmal-upscale-field-label">
                      Tiling Override (optional pair)
                    </span>
                    <div className="nirmal-upscale-grid-2">
                      <div>
                        <label
                          htmlFor={`${baseId}-tile-size`}
                          className="nirmal-upscale-sr-only"
                        >
                          Tile size
                        </label>
                        <input
                          id={`${baseId}-tile-size`}
                          type="text"
                          inputMode="numeric"
                          className="nirmal-upscale-input nirmal-upscale-mono"
                          placeholder="tile_size (auto)"
                          value={tileSizeDraft}
                          disabled={disabled}
                          aria-invalid={tileMismatch}
                          onChange={(e) => handleTileChange('tile_size', e.target.value)}
                        />
                      </div>
                      <div>
                        <label
                          htmlFor={`${baseId}-tile-overlap`}
                          className="nirmal-upscale-sr-only"
                        >
                          Tile overlap
                        </label>
                        <input
                          id={`${baseId}-tile-overlap`}
                          type="text"
                          inputMode="numeric"
                          className="nirmal-upscale-input nirmal-upscale-mono"
                          placeholder="tile_overlap (auto)"
                          value={tileOverlapDraft}
                          disabled={disabled}
                          aria-invalid={tileMismatch || tileOverlapTooLarge}
                          onChange={(e) => handleTileChange('tile_overlap', e.target.value)}
                        />
                      </div>
                    </div>
                    {tileMismatch ? (
                      <p className="nirmal-upscale-field-error" role="alert">
                        Set both to positive integers or leave both blank for engine defaults.
                      </p>
                    ) : tileOverlapTooLarge ? (
                      <p className="nirmal-upscale-field-error" role="alert">
                        tile_overlap must be smaller than tile_size.
                      </p>
                    ) : (
                      <p className="nirmal-upscale-help" style={{ marginTop: 6 }}>
                        Set both to positive integers or leave both blank for engine defaults.
                      </p>
                    )}
                  </div>
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </div>
          </>
        )}

        {/* Durable ~5-minute segmentation (applies to all three v2 modes) */}
        <div className="nirmal-upscale-section" aria-labelledby={`${baseId}-seg-heading`}>
          <div className="nirmal-upscale-section-header">
            <h3 id={`${baseId}-seg-heading`} className="nirmal-upscale-section-title">
              Long-Video Segmentation (Durable Parts)
            </h3>
            <span className="nirmal-upscale-badge nirmal-upscale-badge-pending">
              {settings.segmentation.enabled === 'auto'
                ? 'auto (>300s)'
                : settings.segmentation.enabled
                  ? 'always segmented'
                  : 'single part'}
            </span>
          </div>
          <p className="nirmal-upscale-help">
            Applies across all three modes (<code className="nirmal-upscale-mono">restore_only</code>,{' '}
            <code className="nirmal-upscale-mono">upscale_only</code>, and{' '}
            <code className="nirmal-upscale-mono">restore_then_upscale</code>). Sources longer than
            300 seconds are split into playable, atomically verified ~5-minute parts with zero
            timeline gaps or duplicate frames. Each part becomes openable only after finalization
            and media verification.
            {mode === 'restore_only' && (
              <>
                {' '}
                <strong>Note:</strong> <code className="nirmal-upscale-mono">restore_only</code>{' '}
                requests send <code className="nirmal-upscale-mono">upscale: null</code> per RFC v2,
                so backend segmentation defaults apply (auto &gt;300s, 300s target, ±30s hard-cut
                snap, keep_parts=true).
              </>
            )}
          </p>

          <div className="nirmal-upscale-grid-3">
            <div>
              <label htmlFor={`${baseId}-seg-enabled`} className="nirmal-upscale-field-label">
                Segmentation Mode
              </label>
              <select
                id={`${baseId}-seg-enabled`}
                className="nirmal-upscale-select"
                value={String(settings.segmentation.enabled)}
                disabled={disabled || mode === 'restore_only'}
                onChange={(e) => {
                  const raw = e.target.value;
                  const enabled: SegmentationMode =
                    raw === 'auto' ? 'auto' : raw === 'true' ? true : false;
                  onSettingsChange({
                    ...settings,
                    segmentation: { ...settings.segmentation, enabled },
                  });
                }}
              >
                <option value="auto">auto (segment inputs &gt; 300s)</option>
                <option value="true">true (always segment)</option>
                <option value="false">false (single part)</option>
              </select>
            </div>

            <div>
              <label htmlFor={`${baseId}-seg-target`} className="nirmal-upscale-field-label">
                Target Part Duration (seconds)
              </label>
              <input
                id={`${baseId}-seg-target`}
                type="number"
                min={60}
                max={1800}
                step={1}
                className="nirmal-upscale-input nirmal-upscale-mono"
                value={settings.segmentation.target_part_duration_seconds}
                disabled={disabled || mode === 'restore_only'}
                aria-invalid={
                  !Number.isInteger(settings.segmentation.target_part_duration_seconds) ||
                  settings.segmentation.target_part_duration_seconds < 60 ||
                  settings.segmentation.target_part_duration_seconds > 1800
                }
                onChange={(e) => {
                  const parsed = parseBoundedInt(e.target.value, 60, 1800);
                  const numeric = Number.parseInt(e.target.value, 10);
                  onSettingsChange({
                    ...settings,
                    segmentation: {
                      ...settings.segmentation,
                      target_part_duration_seconds: parsed.valid
                        ? parsed.value!
                        : Number.isFinite(numeric)
                          ? numeric
                          : 0,
                    },
                  });
                }}
              />
              {(!Number.isInteger(settings.segmentation.target_part_duration_seconds) ||
                settings.segmentation.target_part_duration_seconds < 60 ||
                settings.segmentation.target_part_duration_seconds > 1800) && (
                <p className="nirmal-upscale-field-error" role="alert">
                  Must be an integer from 60 through 1800 (default 300).
                </p>
              )}
            </div>

            <div>
              <label htmlFor={`${baseId}-seg-snap`} className="nirmal-upscale-field-label">
                Hard-Cut Snap Tolerance (seconds)
              </label>
              <input
                id={`${baseId}-seg-snap`}
                type="number"
                min={0}
                max={60}
                step={1}
                className="nirmal-upscale-input nirmal-upscale-mono"
                value={settings.segmentation.hard_cut_snap_tolerance_seconds}
                disabled={disabled || mode === 'restore_only'}
                aria-invalid={
                  !Number.isInteger(settings.segmentation.hard_cut_snap_tolerance_seconds) ||
                  settings.segmentation.hard_cut_snap_tolerance_seconds < 0 ||
                  settings.segmentation.hard_cut_snap_tolerance_seconds > 60
                }
                onChange={(e) => {
                  const parsed = parseBoundedInt(e.target.value, 0, 60);
                  const numeric = Number.parseInt(e.target.value, 10);
                  onSettingsChange({
                    ...settings,
                    segmentation: {
                      ...settings.segmentation,
                      hard_cut_snap_tolerance_seconds: parsed.valid
                        ? parsed.value!
                        : Number.isFinite(numeric)
                          ? numeric
                          : -1,
                    },
                  });
                }}
              />
              {(!Number.isInteger(settings.segmentation.hard_cut_snap_tolerance_seconds) ||
                settings.segmentation.hard_cut_snap_tolerance_seconds < 0 ||
                settings.segmentation.hard_cut_snap_tolerance_seconds > 60) && (
                <p className="nirmal-upscale-field-error" role="alert">
                  Must be an integer from 0 through 60 (default 30).
                </p>
              )}
            </div>
          </div>

          <label className="nirmal-upscale-checkbox-row">
            <input
              type="checkbox"
              checked={settings.segmentation.keep_parts}
              disabled={disabled || mode === 'restore_only'}
              onChange={(e) =>
                onSettingsChange({
                  ...settings,
                  segmentation: { ...settings.segmentation, keep_parts: e.target.checked },
                })
              }
            />
            <span>
              Keep verified part files after final assembly (<code>keep_parts</code>).{' '}
              <span className="nirmal-upscale-help">
                Graceful Stop always retains committed ready and partial-ready parts regardless of
                this setting. If disabled, ready parts may be removed only after final output
                verification passes.
              </span>
            </span>
          </label>
        </div>
      </div>
    </section>
  );
}
