import type { SpliceAssemblySummary } from '../../lib/upscaleApiV2';
import { SPLICE_MODES, type OutputSettings, type PreflightCheck, type SpliceMode, type UpscaleMode } from './types';
import './upscale.css';
import { InfoTip } from '../InfoTip.tsx';

type OutputEncoderPreference = 'auto' | 'nvenc' | 'cpu';
type OutputSettingsExt = OutputSettings & {
  encoder_preference?: OutputEncoderPreference;
};

const SPLICE_HELPER_COPY = 'Stream-copies untouched clean GOPs bit-exact on Demosaic / Restore modes; upscaling feeds lossless RGB24 directly.';

function isUpscalingMode(mode: UpscaleMode | undefined): boolean {
  return mode === 'upscale_only'
    || mode === 'upscale_only_and_subtitle'
    || mode === 'restore_then_upscale'
    || mode === 'restore_then_upscale_and_subtitle';
}

function getSpliceModeNote(mode: UpscaleMode | undefined): string | null {
  if (!isUpscalingMode(mode)) return null;
  if (mode === 'restore_then_upscale' || mode === 'restore_then_upscale_and_subtitle') {
    return 'Zero-Intermediate Direct RGB24 Feed (zero intermediate encode); final upscaled output encodes at target resolution.';
  }
  return 'Upscaling encodes at target resolution (no packet copy); restore_then_upscale uses Zero-Intermediate Direct RGB24 Feed (zero intermediate encode).';
}

export type OutputPreflightPanelProps = {
  settings: OutputSettings;
  preflightChecks: PreflightCheck[];
  availableVideoEncoders?: string[] | null;
  mode?: UpscaleMode;
  spliceSummary?: SpliceAssemblySummary | null;
  onSettingsChange: (settings: OutputSettings) => void;
  onBrowseOutputRoot?: () => void;
  onBrowseTempRoot?: () => void;
};

export function OutputPreflightPanel({
  settings,
  preflightChecks,
  availableVideoEncoders = null,
  mode,
  spliceSummary = null,
  onSettingsChange,
  onBrowseOutputRoot,
  onBrowseTempRoot,
}: OutputPreflightPanelProps) {
  const update = <K extends keyof OutputSettings>(key: K, value: OutputSettings[K]) => {
    onSettingsChange({ ...settings, [key]: value });
  };
  const encoderPreference: OutputEncoderPreference =
    (settings as OutputSettingsExt).encoder_preference === 'nvenc' || (settings as OutputSettingsExt).encoder_preference === 'cpu'
      ? ((settings as OutputSettingsExt).encoder_preference as OutputEncoderPreference)
      : 'auto';
  const spliceMode: SpliceMode = settings.splice_mode && SPLICE_MODES.includes(settings.splice_mode)
    ? settings.splice_mode
    : 'auto';
  const spliceModeNote = getSpliceModeNote(mode);
  const applyOutputProfile = (profile: Pick<OutputSettings, 'container' | 'codec' | 'quality'>) => {
    onSettingsChange({ ...settings, ...profile });
  };
  const outputProfiles: Array<{
    id: string;
    label: string;
    detail: string;
    settings: Pick<OutputSettings, 'container' | 'codec' | 'quality'>;
  }> = [
    {
      id: 'auto-safe',
      label: 'Automatic container',
      detail: 'Keep subtitle and attachment compatibility in the container choice.',
      settings: { container: 'auto', codec: 'h264', quality: 'same_as_source' },
    },
    {
      id: 'mp4-compatible',
      label: 'MP4 compatibility',
      detail: 'MP4 with H.264 at source-matched quality.',
      settings: { container: 'mp4', codec: 'h264', quality: 'same_as_source' },
    },
    {
      id: 'mkv-hevc',
      label: 'MKV HEVC',
      detail: 'MKV with HEVC and the higher quality target.',
      settings: { container: 'mkv', codec: 'hevc', quality: 'higher' },
    },
  ];

  return (
    <section className="nirmal-upscale-panel" aria-labelledby="nirmal-upscale-output-title">
      <header className="nirmal-upscale-panel-head">
        <div>
          <p className="nirmal-upscale-eyebrow">OUTPUT SAFETY</p>
          <div className="op-info-host">
            <h2 id="nirmal-upscale-output-title">Output and preflight</h2>
            <InfoTip info="output.section" />
          </div>
        </div>
      </header>
      <div className="nirmal-upscale-advanced-body">
        <fieldset className="nirmal-upscale-fieldset nirmal-output-profiles">
          <legend>Output and mux profiles</legend>
          <div className="nirmal-output-profile-grid">
            {outputProfiles.map((profile) => {
              const names = availableVideoEncoders?.filter((name) => {
                const value = name.toLowerCase();
                if (profile.settings.codec === 'h264') return value.includes('264');
                if (profile.settings.codec === 'hevc') return value.includes('265') || value.includes('hevc');
                return value.includes('av1');
              }) ?? null;
              const selected = settings.container === profile.settings.container
                && settings.codec === profile.settings.codec
                && settings.quality === profile.settings.quality;
              return (
                <button
                  key={profile.id}
                  type="button"
                  className={`nirmal-output-profile${selected ? ' nirmal-output-profile-selected' : ''}`}
                  aria-pressed={selected}
                  onClick={() => applyOutputProfile(profile.settings)}
                >
                  <strong>{profile.label}</strong>
                  <small>{profile.detail}</small>
                  <small className={names?.length === 0 ? 'nirmal-output-profile-warning' : ''}>
                    {names === null
                      ? 'Encoder capability has not been checked.'
                      : names.length > 0
                        ? `FFmpeg candidate: ${names.slice(0, 2).join(', ')}${names.length > 2 ? ` +${names.length - 2}` : ''}`
                        : `No ${profile.settings.codec.toUpperCase()} encoder was listed by the FFmpeg probe.`}
                  </small>
                </button>
              );
            })}
          </div>
          <p className="nirmal-upscale-hint">Profiles only set the selected container, codec, and quality fields. FFmpeg encoder listings are observed candidates, not proof that Nirmal’s processing worker can encode this output.</p>
        </fieldset>

        <div className="nirmal-upscale-field-row">
          <div className="op-info-host">
            <label className="nirmal-upscale-field" htmlFor="nirmal-upscale-output-root">
              <span>Output folder</span>
              <input id="nirmal-upscale-output-root" value={settings.output_root} onChange={(event) => update('output_root', event.currentTarget.value)} placeholder="Choose an absolute local path" />
            </label>
            <InfoTip info="deck.destination" />
          </div>
          {onBrowseOutputRoot && <button className="nirmal-upscale-button nirmal-upscale-button-secondary" type="button" onClick={onBrowseOutputRoot}>Browse…</button>}
        </div>
        <div className="nirmal-upscale-field-row">
          <label className="nirmal-upscale-field" htmlFor="nirmal-upscale-temp-root">
            <span>Temporary folder (optional)</span>
            <input id="nirmal-upscale-temp-root" value={settings.temp_root ?? ''} onChange={(event) => update('temp_root', event.currentTarget.value.trim() ? event.currentTarget.value : null)} placeholder="Use the configured default" />
          </label>
          {onBrowseTempRoot && <button className="nirmal-upscale-button nirmal-upscale-button-secondary" type="button" onClick={onBrowseTempRoot}>Browse…</button>}
        </div>

        <div className="nirmal-upscale-grid">
          <div className="op-info-host">
            <label className="nirmal-upscale-field" htmlFor="nirmal-upscale-container">
              <span>Container</span>
              <select id="nirmal-upscale-container" value={settings.container} onChange={(event) => update('container', event.currentTarget.value as OutputSettings['container'])}>
                <option value="auto">Automatic</option>
                <option value="mp4">MP4</option>
                <option value="mkv">MKV</option>
              </select>
            </label>
            <InfoTip info="output.container" />
          </div>
          <div className="op-info-host">
            <label className="nirmal-upscale-field" htmlFor="nirmal-upscale-codec">
              <span>Video codec</span>
              <select id="nirmal-upscale-codec" value={settings.codec} onChange={(event) => update('codec', event.currentTarget.value as OutputSettings['codec'])}>
                <option value="h264">H.264</option>
                <option value="hevc">HEVC</option>
                <option value="av1">AV1</option>
              </select>
            </label>
            <InfoTip info="convert.codec" />
          </div>
          <div className="op-info-host">
            <label className="nirmal-upscale-field" htmlFor="nirmal-upscale-encoder">
              <span>Encoder</span>
              <select
                id="nirmal-upscale-encoder"
                value={encoderPreference}
                onChange={(event) => {
                  const nextSettings: OutputSettingsExt = {
                    ...settings,
                    encoder_preference: event.currentTarget.value as OutputEncoderPreference,
                  };
                  onSettingsChange(nextSettings);
                }}
              >
                <option value="auto">Auto (NVENC if available)</option>
                <option value="nvenc">NVIDIA NVENC</option>
                <option value="cpu">CPU Software</option>
              </select>
            </label>
            <InfoTip info="convert.encoder" />
          </div>
          <label className="nirmal-upscale-field" htmlFor="nirmal-upscale-quality">
            <span>Output quality</span>
            <select id="nirmal-upscale-quality" value={settings.quality} onChange={(event) => update('quality', event.currentTarget.value as OutputSettings['quality'])}>
              <option value="same_as_source">Same as source</option>
              <option value="higher">Higher</option>
            </select>
          </label>
          <label className="nirmal-upscale-field" htmlFor="nirmal-upscale-overwrite">
            <span>Existing output</span>
            <select id="nirmal-upscale-overwrite" value={settings.overwrite} onChange={(event) => update('overwrite', event.currentTarget.value as OutputSettings['overwrite'])}>
              <option value="reject">Reject collision</option>
              <option value="replace">Replace explicitly</option>
            </select>
          </label>
          <div className="op-info-host">
            <label className="nirmal-upscale-field" htmlFor="nirmal-splice-mode">
              <span>Smart Splicing</span>
              <select
                id="nirmal-splice-mode"
                value={spliceMode}
                aria-describedby="nirmal-splice-mode-help"
                onChange={(event) => update('splice_mode', event.currentTarget.value as SpliceMode)}
              >
                <option value="auto">Auto (Smart GOP with safe fallback)</option>
                <option value="smart_gop">Smart GOP only (fail if ineligible)</option>
                <option value="full_reencode">Full re-encode</option>
              </select>
            </label>
            <InfoTip info="output.smartSplice" />
          </div>
        </div>
        <p id="nirmal-splice-mode-help" className="nirmal-upscale-hint">{SPLICE_HELPER_COPY}</p>
        {spliceModeNote && (
          <p className="nirmal-upscale-hint" role="note" style={{ color: 'var(--nrm-text-primary)' }}>
            {spliceModeNote}
          </p>
        )}
        {spliceSummary && (
          <section
            aria-label="Clean packet-copy summary"
            style={{
              display: 'grid',
              gap: '4px',
              padding: '8px 10px',
              border: '1px solid var(--nrm-border)',
              borderRadius: 'var(--nrm-radius-sm)',
              background: 'var(--nrm-bg-panel)',
              fontSize: '0.75rem',
              color: 'var(--nrm-text-muted)',
              fontVariantNumeric: 'tabular-nums',
            }}
          >
            <strong style={{ color: 'var(--nrm-text-primary)' }}>
              {spliceSummary.clean_passthrough_packet_copied === true
                ? 'Bit-exact packet copy'
                : spliceSummary.clean_passthrough_packet_copied === false
                  ? 'Re-encoded output'
                  : 'Packet-copy status not reported'}
            </strong>
            <span>
              Packet-copied frames: {spliceSummary.packet_copied_frame_count ?? '—'} · Re-encoded frames: {spliceSummary.reencoded_frame_count ?? '—'}
            </span>
            {spliceSummary.fallback_reasons.length > 0 && (
              <span>Fallback reasons: {spliceSummary.fallback_reasons.join(', ')}</span>
            )}
          </section>
        )}
        <p className="nirmal-upscale-hint">Automatic container selection uses MKV when needed for supported subtitle or attachment streams. Output collisions are resolved before jobs start with deterministic names. Encoding prefers NVIDIA NVENC hardware acceleration with automatic CPU software fallback (<code>libx264</code> / <code>libx265</code> / <code>libsvtav1</code>) when unavailable.</p>

        <section className="nirmal-upscale-color-policy" aria-labelledby="nirmal-upscale-color-title">
          <p className="nirmal-upscale-eyebrow">COLOR POLICY</p>
          <h3 id="nirmal-upscale-color-title">SDR BT.709 only</h3>
          <p>HDR or wide-gamut input is blocked unless a registered engine has a tested color-managed path. This panel does not claim that media color probing has passed.</p>
          <code>{settings.color_policy}</code>
        </section>

        <section className="nirmal-upscale-preflight" aria-labelledby="nirmal-upscale-preflight-title" aria-live="polite">
          <h3 id="nirmal-upscale-preflight-title">Backend preflight checks</h3>
          {preflightChecks.length === 0 ? (
            <p className="nirmal-upscale-muted">No backend preflight results reported yet.</p>
          ) : (
            <ul className="nirmal-upscale-check-list">
              {preflightChecks.map((check) => (
                <li key={check.id} className={`nirmal-upscale-check nirmal-upscale-check-${check.status}`}>
                  <span className="nirmal-upscale-check-status">{check.status}</span>
                  <span><strong>{check.label}</strong><small>{check.detail}</small></span>
                </li>
              ))}
            </ul>
          )}
        </section>
      </div>
    </section>
  );
}
