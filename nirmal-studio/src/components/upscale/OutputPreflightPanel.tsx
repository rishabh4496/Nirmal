import type { OutputSettings, PreflightCheck } from './types';
import './upscale.css';

export type OutputPreflightPanelProps = {
  settings: OutputSettings;
  preflightChecks: PreflightCheck[];
  onSettingsChange: (settings: OutputSettings) => void;
  onBrowseOutputRoot?: () => void;
  onBrowseTempRoot?: () => void;
};

export function OutputPreflightPanel({
  settings,
  preflightChecks,
  onSettingsChange,
  onBrowseOutputRoot,
  onBrowseTempRoot,
}: OutputPreflightPanelProps) {
  const update = <K extends keyof OutputSettings>(key: K, value: OutputSettings[K]) => {
    onSettingsChange({ ...settings, [key]: value });
  };

  return (
    <section className="nirmal-upscale-panel" aria-labelledby="nirmal-upscale-output-title">
      <header className="nirmal-upscale-panel-head">
        <div>
          <p className="nirmal-upscale-eyebrow">OUTPUT SAFETY</p>
          <h2 id="nirmal-upscale-output-title">Output and preflight</h2>
        </div>
      </header>
      <div className="nirmal-upscale-advanced-body">
        <div className="nirmal-upscale-field-row">
          <label className="nirmal-upscale-field" htmlFor="nirmal-upscale-output-root">
            <span>Output folder</span>
            <input id="nirmal-upscale-output-root" value={settings.output_root} onChange={(event) => update('output_root', event.currentTarget.value)} placeholder="Choose an absolute local path" />
          </label>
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
          <label className="nirmal-upscale-field" htmlFor="nirmal-upscale-container">
            <span>Container</span>
            <select id="nirmal-upscale-container" value={settings.container} onChange={(event) => update('container', event.currentTarget.value as OutputSettings['container'])}>
              <option value="auto">Automatic</option>
              <option value="mp4">MP4</option>
              <option value="mkv">MKV</option>
            </select>
          </label>
          <label className="nirmal-upscale-field" htmlFor="nirmal-upscale-codec">
            <span>Video codec</span>
            <select id="nirmal-upscale-codec" value={settings.codec} onChange={(event) => update('codec', event.currentTarget.value as OutputSettings['codec'])}>
              <option value="h264">H.264</option>
              <option value="hevc">HEVC</option>
              <option value="av1">AV1</option>
            </select>
          </label>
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
        </div>
        <p className="nirmal-upscale-hint">Automatic container selection uses MKV when needed for supported subtitle or attachment streams. Output collisions are resolved before jobs start with deterministic names.</p>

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
