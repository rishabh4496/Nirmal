import type {
  OutputContainer,
  PreflightCheck,
  SubtitleWorkflowSettings,
  UpscaleMode,
} from './types';
import {
  MODE_LABELS,
  NIR013_PINNED_CHECKPOINT,
  SUBTITLE_CHECKPOINTS,
  SUBTITLE_WORKFLOW_POLICIES,
  describeSubtitleContainerBehavior,
  isNir014ContractSubtitleMode,
  isSubtitleMode,
  isValidSubtitleCheckpoint,
  modeNeedsRestoration,
  modeNeedsUpscale,
} from './subtitleWorkflow';
import './upscale.css';

export type SubtitleWorkflowPanelProps = {
  mode: UpscaleMode;
  settings: SubtitleWorkflowSettings;
  outputContainer: OutputContainer;
  readinessChecks: PreflightCheck[];
  onSettingsChange: (settings: SubtitleWorkflowSettings) => void;
  onOutputContainerChange: (container: OutputContainer) => void;
};

function modeDescription(mode: UpscaleMode): string {
  switch (mode) {
    case 'subtitle_only':
      return 'Generate English SRT subtitles from source audio without running restoration or upscaling. Inputs that already contain subtitle streams are skipped without creating a job or output.';
    case 'restore_only_and_subtitle':
      return 'Restore/demosaic video and generate English subtitles when no subtitle stream exists. This combined mode remains gated and blocked until the connected API v2 backend exposes readiness and executor support for it.';
    case 'upscale_only_and_subtitle':
      return 'Upscale video and generate English subtitles when no subtitle stream exists. This combined mode remains gated and blocked until the connected API v2 backend exposes readiness and executor support for it.';
    case 'restore_then_upscale_and_subtitle':
      return 'Restore/demosaic, upscale, and preserve or generate English subtitles. Requires valid restoration settings, a selectable upscale model, and a ready local subtitle engine.';
    default:
      return '';
  }
}

export function SubtitleWorkflowPanel({
  mode,
  settings,
  outputContainer,
  readinessChecks,
  onSettingsChange,
  onOutputContainerChange,
}: SubtitleWorkflowPanelProps) {
  if (!isSubtitleMode(mode)) return null;

  const update = <K extends keyof SubtitleWorkflowSettings>(
    key: K,
    value: SubtitleWorkflowSettings[K],
  ) => {
    onSettingsChange({ ...settings, [key]: value });
  };

  const subtitleChecks = readinessChecks.filter(
    (check) => check.id.startsWith('subtitle-')
      || (modeNeedsRestoration(mode) && check.id === 'restoration-settings')
      || (modeNeedsUpscale(mode) && check.id === 'model-selection'),
  );
  const contractSupported = isNir014ContractSubtitleMode(mode);
  const checkpointSupported = isValidSubtitleCheckpoint(settings.checkpoint);
  const rawCheckpoint = String(settings.checkpoint ?? '');
  const checkpointDisplay = rawCheckpoint || '(empty)';
  const checkpointDescribedBy = checkpointSupported
    ? 'nirmal-subtitle-checkpoint-hint'
    : 'nirmal-subtitle-checkpoint-error nirmal-subtitle-checkpoint-hint';
  const blockedCount = subtitleChecks.filter((check) => check.status === 'blocked').length;
  const pendingCount = subtitleChecks.filter((check) => check.status === 'pending').length;
  const readyCount = subtitleChecks.filter((check) => check.status === 'ready').length;
  const readinessSummary = `${blockedCount} blocked, ${pendingCount} pending, ${readyCount} ready.`;

  return (
    <section className="nirmal-upscale-panel" aria-labelledby="nirmal-subtitle-workflow-title">
      <header className="nirmal-upscale-panel-head">
        <div>
          <p className="nirmal-upscale-eyebrow">SUBTITLE WORKFLOW · NIR-015</p>
          <h2 id="nirmal-subtitle-workflow-title">{MODE_LABELS[mode]}</h2>
        </div>
        <span className="nirmal-upscale-protocol">
          {contractSupported ? 'Draft contract · gated' : 'Combined mode · gated'}
        </span>
      </header>

      <p className="nirmal-upscale-muted nirmal-subtitle-description">
        {modeDescription(mode)}
      </p>

      <div className="nirmal-upscale-grid nirmal-subtitle-settings-grid">
        <div className="nirmal-subtitle-policy-card">
          <span className="nirmal-subtitle-policy-label">{SUBTITLE_WORKFLOW_POLICIES.sourceLanguage.label} (client-captured)</span>
          <strong>{SUBTITLE_WORKFLOW_POLICIES.sourceLanguage.status}</strong>
          <small>{SUBTITLE_WORKFLOW_POLICIES.sourceLanguage.detail}</small>
        </div>
        <div className="nirmal-subtitle-policy-card">
          <span className="nirmal-subtitle-policy-label">{SUBTITLE_WORKFLOW_POLICIES.outputLanguage.label} (client-captured)</span>
          <strong>{SUBTITLE_WORKFLOW_POLICIES.outputLanguage.status}</strong>
          <small>{SUBTITLE_WORKFLOW_POLICIES.outputLanguage.detail}</small>
        </div>
      </div>

      <div className="nirmal-upscale-grid nirmal-subtitle-settings-grid">
        <div className="nirmal-upscale-field">
          <label htmlFor="nirmal-subtitle-checkpoint">Whisper checkpoint</label>
          <select
            id="nirmal-subtitle-checkpoint"
            value={checkpointSupported ? settings.checkpoint : rawCheckpoint}
            aria-invalid={!checkpointSupported}
            aria-describedby={checkpointDescribedBy}
            onChange={(event) => {
              const next = event.currentTarget.value;
              if (isValidSubtitleCheckpoint(next)) {
                update('checkpoint', next);
              }
            }}
          >
            {!checkpointSupported && (
              <option value={rawCheckpoint} disabled>
                {checkpointDisplay} (unsupported legacy value)
              </option>
            )}
            {SUBTITLE_CHECKPOINTS.map((checkpoint) => (
              <option key={checkpoint} value={checkpoint}>
                {checkpoint} (pinned)
              </option>
            ))}
          </select>
          {!checkpointSupported && (
            <div className="nirmal-subtitle-checkpoint-invalid">
              <small id="nirmal-subtitle-checkpoint-error" className="nirmal-upscale-error-text" role="alert">
                Unsupported checkpoint ({checkpointDisplay}). Only <code>{NIR013_PINNED_CHECKPOINT}</code> is accepted; other values are rejected by the backend as <code>unknown_checkpoint</code>.
              </small>
              <button
                className="nirmal-upscale-button nirmal-upscale-button-small nirmal-subtitle-checkpoint-reset"
                type="button"
                onClick={() => update('checkpoint', NIR013_PINNED_CHECKPOINT)}
              >
                Reset to {NIR013_PINNED_CHECKPOINT}
              </button>
            </div>
          )}
          <small id="nirmal-subtitle-checkpoint-hint" className="nirmal-upscale-hint">
            Only <code>{NIR013_PINNED_CHECKPOINT}</code> is supported by backend NIR-013/NIR-014. Legacy values (<code>auto</code>, <code>large-v3</code>, <code>medium</code>, <code>tiny</code>) are removed because the backend rejects them as <code>unknown_checkpoint</code>.
          </small>
        </div>
        <label className="nirmal-upscale-field" htmlFor="nirmal-subtitle-device">
          <span>Subtitle device</span>
          <select
            id="nirmal-subtitle-device"
            value={settings.device}
            onChange={(event) => update('device', event.currentTarget.value as SubtitleWorkflowSettings['device'])}
          >
            <option value="auto">Automatic</option>
            <option value="cuda">CUDA</option>
            <option value="cpu">CPU</option>
          </select>
          <small className="nirmal-upscale-hint">
            Explicit CUDA fails closed if CTranslate2 cannot see a CUDA device.
          </small>
        </label>
      </div>

      <div className="nirmal-upscale-grid nirmal-subtitle-settings-grid">
        <label className="nirmal-upscale-field" htmlFor="nirmal-subtitle-container">
          <span>Output container behavior</span>
          <select
            id="nirmal-subtitle-container"
            value={outputContainer}
            onChange={(event) => onOutputContainerChange(event.currentTarget.value as OutputContainer)}
          >
            <option value="auto">Automatic (prefer MP4, then MKV)</option>
            <option value="mp4">MP4 (mov_text only)</option>
            <option value="mkv">MKV (subrip/ass/webvtt)</option>
          </select>
          <small className="nirmal-upscale-hint">{describeSubtitleContainerBehavior(outputContainer)}</small>
        </label>

        <div className="nirmal-subtitle-policy-card">
          <label className="nirmal-upscale-checkbox" htmlFor="nirmal-subtitle-skip-existing">
            <input
              id="nirmal-subtitle-skip-existing"
              type="checkbox"
              checked={settings.skip_if_subtitles_exist}
              onChange={(event) => update('skip_if_subtitles_exist', event.currentTarget.checked)}
            />
            <span>{SUBTITLE_WORKFLOW_POLICIES.existingSubtitles.label} (client-captured)</span>
          </label>
          <strong>
            {settings.skip_if_subtitles_exist
              ? SUBTITLE_WORKFLOW_POLICIES.existingSubtitles.skipStatus
              : SUBTITLE_WORKFLOW_POLICIES.existingSubtitles.noSkipStatus}
          </strong>
          <small>
            {settings.skip_if_subtitles_exist
              ? SUBTITLE_WORKFLOW_POLICIES.existingSubtitles.skipDetail
              : SUBTITLE_WORKFLOW_POLICIES.existingSubtitles.noSkipDetail}
          </small>
        </div>
      </div>

      <section
        className="nirmal-upscale-preflight nirmal-subtitle-readiness"
        aria-labelledby="nirmal-subtitle-readiness-title"
      >
        <h3 id="nirmal-subtitle-readiness-title">Subtitle capability and readiness gates</h3>
        <p className="nirmal-upscale-muted" role="status" aria-live="polite" aria-atomic="true">
          {readinessSummary}
        </p>
        <ul className="nirmal-upscale-check-list">
          {subtitleChecks.map((check) => (
            <li key={check.id} className={`nirmal-upscale-check nirmal-upscale-check-${check.status}`}>
              <span className="nirmal-upscale-check-status">{check.status}</span>
              <span><strong>{check.label}</strong><small>{check.detail}</small></span>
            </li>
          ))}
        </ul>
      </section>
    </section>
  );
}
