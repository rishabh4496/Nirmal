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
  isSubtitleMode,
  isValidSubtitleCheckpoint,
  modeNeedsRestoration,
  modeNeedsUpscale,
} from './subtitleWorkflow';
import './upscale.css';
import { InfoTip } from '../InfoTip.tsx';

type SubtitleWorkflowExt = SubtitleWorkflowSettings & {
  vad_filter?: boolean;
  sidecar_srt?: boolean;
};

const FREE_MIT_WHISPER_CATALOG: readonly {
  id: string;
  label: string;
  size: string;
  speed: string;
}[] = [
  { id: 'faster-whisper-tiny', label: 'Tiny', size: '~75 MB', speed: 'Fastest draft · ~1 GB VRAM' },
  { id: 'faster-whisper-base', label: 'Base', size: '~145 MB', speed: 'Fast · ~1 GB VRAM' },
  { id: 'faster-whisper-small', label: 'Small', size: '~485 MB', speed: 'Balanced default · ~2 GB VRAM' },
  { id: 'faster-whisper-medium', label: 'Medium', size: '~1.5 GB', speed: 'High accuracy · ~5 GB VRAM' },
  { id: 'faster-whisper-large-v3-turbo', label: 'Large v3 Turbo', size: '~1.6 GB', speed: 'Best speed/accuracy · ~6 GB VRAM' },
];

const WHISPER_META_BY_ID = new Map(FREE_MIT_WHISPER_CATALOG.map((item) => [item.id, item]));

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
      return 'Restore/demosaic video and generate English subtitles when no subtitle stream exists. Submission follows live pipeline, processing-worker, and subtitle readiness.';
    case 'upscale_only_and_subtitle':
      return 'Upscale video and generate English subtitles when no subtitle stream exists. Submission follows live pipeline, processing-worker, model, and subtitle readiness.';
    case 'restore_then_upscale_and_subtitle':
      return 'Restore/demosaic, upscale, and preserve or generate English subtitles. Submission follows live pipeline, processing-worker, model, and subtitle readiness.';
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
      || check.id === 'api-v2-route'
      || check.id === 'processing-workers'
      || check.id === 'pipeline-readiness'
      || (modeNeedsRestoration(mode) && check.id === 'restoration-settings')
      || (modeNeedsUpscale(mode) && check.id === 'model-selection'),
  );
  const checkpointSupported = isValidSubtitleCheckpoint(settings.checkpoint);
  const rawCheckpoint = String(settings.checkpoint ?? '');
  const checkpointDisplay = rawCheckpoint || '(empty)';
  const checkpointDescribedBy = checkpointSupported
    ? 'nirmal-subtitle-checkpoint-hint'
    : 'nirmal-subtitle-checkpoint-error nirmal-subtitle-checkpoint-hint';
  const settingsExt = settings as SubtitleWorkflowExt;
  const vadFilterEnabled = settingsExt.vad_filter ?? false;
  const taskMode: 'auto' | 'transcribe' | 'translate' = settings.task ?? 'auto';
  const saveSrtSidecar = settingsExt.sidecar_srt ?? false;
  const blockedCount = subtitleChecks.filter((check) => check.status === 'blocked').length;
  const pendingCount = subtitleChecks.filter((check) => check.status === 'pending').length;
  const readyCount = subtitleChecks.filter((check) => check.status === 'ready').length;
  const readinessSummary = `${blockedCount} blocked, ${pendingCount} pending, ${readyCount} ready.`;

  return (
    <section className="nirmal-upscale-panel" aria-labelledby="nirmal-subtitle-workflow-title">
      <header className="nirmal-upscale-panel-head">
        <div>
          <p className="nirmal-upscale-eyebrow">SUBTITLE WORKFLOW · NIR-015</p>
          <div className="op-info-host">
            <h2 id="nirmal-subtitle-workflow-title">{MODE_LABELS[mode]}</h2>
            <InfoTip info="subtitles.section" />
          </div>
        </div>
        <span className="nirmal-upscale-protocol">
          {blockedCount > 0 ? 'Readiness blocked' : pendingCount > 0 ? 'Checking readiness' : 'API v2 ready'}
        </span>
      </header>

      <p className="nirmal-upscale-muted nirmal-subtitle-description">
        {modeDescription(mode)}
      </p>

      <div className="nirmal-upscale-grid nirmal-subtitle-settings-grid">
        <div className="op-info-host">
          <label className="nirmal-upscale-field" htmlFor="nirmal-subtitle-source-language">
            <span>Source language</span>
            <input
              id="nirmal-subtitle-source-language"
              type="text"
              value={settings.source_language ?? 'auto'}
              placeholder="auto (or ISO code, e.g. ja, ko, zh, en)"
              onChange={(event) => {
                const raw = event.currentTarget.value.trim();
                update('source_language', raw.length === 0 ? 'auto' : raw);
              }}
            />
            <small className="nirmal-upscale-hint">
              Use <code>auto</code> for automatic language detection, or specify an ISO-639-1 code (e.g. <code>ja</code>, <code>ko</code>, <code>es</code>) sent in <code>request.subtitle.source_language</code>.
            </small>
          </label>
          <InfoTip info="subtitles.task" />
        </div>
        <div className="nirmal-subtitle-policy-card">
          <span className="nirmal-subtitle-policy-label">{SUBTITLE_WORKFLOW_POLICIES.outputLanguage.label}</span>
          <strong>{taskMode === 'transcribe' ? 'Source language transcript' : SUBTITLE_WORKFLOW_POLICIES.outputLanguage.status}</strong>
          <small>
            {taskMode === 'transcribe'
              ? 'Transcribes spoken dialogue in its detected or specified source language.'
              : SUBTITLE_WORKFLOW_POLICIES.outputLanguage.detail}
          </small>
        </div>
      </div>

      <div className="nirmal-upscale-grid nirmal-subtitle-settings-grid">
        <div className="nirmal-upscale-field">
          <div className="op-info-host">
            <label htmlFor="nirmal-subtitle-checkpoint">Whisper checkpoint</label>
            <InfoTip info="subtitles.checkpoint" />
          </div>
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
            {SUBTITLE_CHECKPOINTS.map((checkpoint) => {
              const meta = WHISPER_META_BY_ID.get(checkpoint);
              const optionLabel = meta
                ? `${meta.label} (${meta.size}) — ${meta.speed}`
                : checkpoint;
              return (
                <option key={checkpoint} value={checkpoint}>
                  {optionLabel}
                </option>
              );
            })}
          </select>
          {!checkpointSupported && (
            <div className="nirmal-subtitle-checkpoint-invalid">
              <small id="nirmal-subtitle-checkpoint-error" className="nirmal-upscale-error-text" role="alert">
                Unsupported checkpoint ({checkpointDisplay}). Supported checkpoints: {SUBTITLE_CHECKPOINTS.join(', ')}; unknown values are rejected by the backend as <code>unknown_checkpoint</code>.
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
            All 5 MIT-licensed Faster-Whisper checkpoints are available offline ({SUBTITLE_CHECKPOINTS.join(', ')}). Unknown checkpoint IDs are rejected by the backend as <code>unknown_checkpoint</code>.
          </small>
        </div>
        <div className="op-info-host">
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
          <InfoTip info="subtitles.device" />
        </div>
      </div>

      <div className="nirmal-upscale-grid nirmal-subtitle-settings-grid">
        <div className="op-info-host">
          <label className="nirmal-upscale-field" htmlFor="nirmal-subtitle-task">
            <span>Language / task</span>
            <select
              id="nirmal-subtitle-task"
              value={taskMode}
              onChange={(event) => {
                const raw = event.currentTarget.value;
                const nextTask: SubtitleWorkflowSettings['task'] =
                  raw === 'transcribe' || raw === 'translate' ? raw : undefined;
                onSettingsChange({
                  ...settings,
                  task: nextTask,
                });
              }}
            >
              <option value="auto">Auto → English</option>
              <option value="transcribe">Transcribe source language</option>
              <option value="translate">Translate to English</option>
            </select>
            <small className="nirmal-upscale-hint">
              Controls whether non-English audio is translated to English or transcribed in its source language.
            </small>
          </label>
          <InfoTip info="subtitles.task" />
        </div>

        <div className="nirmal-subtitle-policy-card">
          <div className="op-info-host">
            <label className="nirmal-upscale-checkbox" htmlFor="nirmal-subtitle-vad-filter">
              <input
                id="nirmal-subtitle-vad-filter"
                type="checkbox"
                checked={vadFilterEnabled}
                onChange={(event) => {
                  const nextSettings: SubtitleWorkflowExt = {
                    ...settings,
                    vad_filter: event.currentTarget.checked,
                  };
                  onSettingsChange(nextSettings);
                }}
              />
              <span>VAD speech filter</span>
            </label>
            <InfoTip info="subtitles.vad" />
          </div>
          <small>Suppresses non-speech silence and background noise before decoding.</small>
          <div className="op-info-host">
            <label className="nirmal-upscale-checkbox" htmlFor="nirmal-subtitle-save-srt">
              <input
                id="nirmal-subtitle-save-srt"
                type="checkbox"
                checked={saveSrtSidecar}
                onChange={(event) => {
                  const nextSettings: SubtitleWorkflowExt = {
                    ...settings,
                    sidecar_srt: event.currentTarget.checked,
                  };
                  onSettingsChange(nextSettings);
                }}
              />
              <span>Export .srt sidecar</span>
            </label>
            <InfoTip info="subtitles.srt" />
          </div>
          <small>Saves a standalone .srt file beside the output video in addition to muxed tracks.</small>
        </div>
      </div>

      <div className="nirmal-upscale-grid nirmal-subtitle-settings-grid">
        <div className="op-info-host">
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
          <InfoTip info="subtitles.container" />
        </div>

        <div className="nirmal-subtitle-policy-card">
          <label className="nirmal-upscale-checkbox" htmlFor="nirmal-subtitle-skip-existing">
            <input
              id="nirmal-subtitle-skip-existing"
              type="checkbox"
              checked={settings.skip_if_subtitles_exist}
              onChange={(event) => update('skip_if_subtitles_exist', event.currentTarget.checked)}
            />
            <span>{SUBTITLE_WORKFLOW_POLICIES.existingSubtitles.label}</span>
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
