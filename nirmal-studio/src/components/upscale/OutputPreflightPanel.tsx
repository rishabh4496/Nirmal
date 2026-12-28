import { useId } from 'react';
import type {
  OutputCodec,
  OutputContainer,
  OutputQuality,
  OutputSettings,
  OverwritePolicy,
  PreflightCheck,
} from './types.ts';
import './upscale.css';

export type OutputPreflightPanelProps = {
  output: OutputSettings;
  onOutputChange: (next: OutputSettings) => void;
  preflightChecks: PreflightCheck[];
  onBrowseOutputRoot?: () => void;
  onBrowseTempRoot?: () => void;
  disabled?: boolean;
};

const STATUS_BADGE_CLASS: Record<PreflightCheck['status'], string> = {
  ready: 'nirmal-upscale-badge-ready',
  warning: 'nirmal-upscale-badge-warning',
  blocked: 'nirmal-upscale-badge-blocked',
  pending: 'nirmal-upscale-badge-pending',
};

export function OutputPreflightPanel({
  output,
  onOutputChange,
  preflightChecks,
  onBrowseOutputRoot,
  onBrowseTempRoot,
  disabled = false,
}: OutputPreflightPanelProps) {
  const baseId = useId();

  const blockedCount = preflightChecks.filter((c) => c.status === 'blocked').length;
  const warningCount = preflightChecks.filter((c) => c.status === 'warning').length;
  const pendingCount = preflightChecks.filter((c) => c.status === 'pending').length;
  const readyCount = preflightChecks.filter((c) => c.status === 'ready').length;

  return (
    <section className="nirmal-upscale-card" aria-labelledby={`${baseId}-heading`}>
      <header className="nirmal-upscale-card-header">
        <div>
          <p className="nirmal-upscale-eyebrow">Output &amp; Preflight</p>
          <h2 id={`${baseId}-heading`} className="nirmal-upscale-title">
            Output Destination, Encoding &amp; SDR BT.709 Gate
          </h2>
          <p className="nirmal-upscale-subtitle">
            Deterministic naming and pre-launch collision resolution. Checks reflect real backend
            probes only.
          </p>
        </div>
        <span className="nirmal-upscale-badge nirmal-upscale-badge-pending">
          color_policy: {output.color_policy}
        </span>
      </header>

      <div className="nirmal-upscale-card-body">
        {/* Paths */}
        <div className="nirmal-upscale-section">
          <div className="nirmal-upscale-grid-2">
            <div>
              <label htmlFor={`${baseId}-output-root`} className="nirmal-upscale-field-label">
                Output Root Directory
              </label>
              <div className="nirmal-upscale-input-group">
                <input
                  id={`${baseId}-output-root`}
                  type="text"
                  className="nirmal-upscale-input nirmal-upscale-mono"
                  placeholder="e.g. F:\Restored\Upscaled"
                  value={output.output_root}
                  disabled={disabled}
                  onChange={(e) =>
                    onOutputChange({ ...output, output_root: e.target.value })
                  }
                />
                {onBrowseOutputRoot && (
                  <button
                    type="button"
                    className="nirmal-upscale-btn"
                    disabled={disabled}
                    onClick={onBrowseOutputRoot}
                  >
                    Browse
                  </button>
                )}
              </div>
              <p className="nirmal-upscale-help" style={{ marginTop: 6 }}>
                Authoritative destination root for final outputs in API v2 jobs and batches.
              </p>
            </div>

            <div>
              <label htmlFor={`${baseId}-temp-root`} className="nirmal-upscale-field-label">
                Temporary Workspace (optional)
              </label>
              <div className="nirmal-upscale-input-group">
                <input
                  id={`${baseId}-temp-root`}
                  type="text"
                  className="nirmal-upscale-input nirmal-upscale-mono"
                  placeholder="Leave blank for server default"
                  value={output.temp_root ?? ''}
                  disabled={disabled}
                  onChange={(e) => {
                    const val = e.target.value;
                    onOutputChange({
                      ...output,
                      temp_root: val.trim() === '' ? null : val,
                    });
                  }}
                />
                {onBrowseTempRoot && (
                  <button
                    type="button"
                    className="nirmal-upscale-btn"
                    disabled={disabled}
                    onClick={onBrowseTempRoot}
                  >
                    Browse
                  </button>
                )}
              </div>
              <p className="nirmal-upscale-help" style={{ marginTop: 6 }}>
                Optional directory for lossless frame/chunk intermediates.
              </p>
            </div>
          </div>
        </div>

        {/* Encoding & collision controls */}
        <div className="nirmal-upscale-section">
          <div className="nirmal-upscale-grid-3">
            <div>
              <label htmlFor={`${baseId}-container`} className="nirmal-upscale-field-label">
                Container
              </label>
              <select
                id={`${baseId}-container`}
                className="nirmal-upscale-select"
                value={output.container}
                disabled={disabled}
                onChange={(e) =>
                  onOutputChange({
                    ...output,
                    container: e.target.value as OutputContainer,
                  })
                }
              >
                <option value="auto">auto (MKV for subtitles/attachments)</option>
                <option value="mp4">mp4</option>
                <option value="mkv">mkv</option>
              </select>
              <p className="nirmal-upscale-help" style={{ marginTop: 6 }}>
                <code className="nirmal-upscale-mono">auto</code> picks MKV when needed to preserve
                supported subtitle or attachment streams.
              </p>
            </div>

            <div>
              <label htmlFor={`${baseId}-codec`} className="nirmal-upscale-field-label">
                Codec
              </label>
              <select
                id={`${baseId}-codec`}
                className="nirmal-upscale-select"
                value={output.codec}
                disabled={disabled}
                onChange={(e) =>
                  onOutputChange({ ...output, codec: e.target.value as OutputCodec })
                }
              >
                <option value="h264">h264</option>
                <option value="hevc">hevc</option>
                <option value="av1">av1</option>
              </select>
            </div>

            <div>
              <label htmlFor={`${baseId}-quality`} className="nirmal-upscale-field-label">
                Encode Quality
              </label>
              <select
                id={`${baseId}-quality`}
                className="nirmal-upscale-select"
                value={output.quality}
                disabled={disabled}
                onChange={(e) =>
                  onOutputChange({ ...output, quality: e.target.value as OutputQuality })
                }
              >
                <option value="same_as_source">same_as_source</option>
                <option value="higher">higher</option>
              </select>
            </div>
          </div>

          <div style={{ marginTop: 6 }}>
            <label htmlFor={`${baseId}-overwrite`} className="nirmal-upscale-field-label">
              Overwrite Policy
            </label>
            <select
              id={`${baseId}-overwrite`}
              className="nirmal-upscale-select"
              style={{ maxWidth: 320 }}
              value={output.overwrite}
              disabled={disabled}
              onChange={(e) =>
                onOutputChange({
                  ...output,
                  overwrite: e.target.value as OverwritePolicy,
                })
              }
            >
              <option value="reject">reject (default — fail on collision)</option>
              <option value="replace">replace (overwrite existing output)</option>
            </select>
            <p className="nirmal-upscale-help" style={{ marginTop: 6 }}>
              Deterministic output names are used. Collisions are resolved before any job starts.
            </p>
          </div>
        </div>

        {/* SDR BT.709 Preflight */}
        <div className="nirmal-upscale-section">
          <div className="nirmal-upscale-label-row">
            <span className="nirmal-upscale-label">SDR BT.709 Preflight</span>
            <div className="nirmal-upscale-summary-stats" style={{ gap: 10 }}>
              <span>
                Ready: <strong className="nirmal-upscale-stat-value">{readyCount}</strong>
              </span>
              <span>
                Pending: <strong className="nirmal-upscale-stat-value">{pendingCount}</strong>
              </span>
              <span>
                Warning: <strong className="nirmal-upscale-stat-value">{warningCount}</strong>
              </span>
              <span>
                Blocked: <strong className="nirmal-upscale-stat-value">{blockedCount}</strong>
              </span>
            </div>
          </div>

          <div className="nirmal-upscale-callout" role="note">
            <span className="nirmal-upscale-callout-title">
              Color policy: <code className="nirmal-upscale-mono">sdr_bt709_only</code>
            </span>
            <span>
              HDR and wide-gamut inputs fail preflight with{' '}
              <code className="nirmal-upscale-mono">unsupported_color_profile</code> unless a
              registered engine explicitly supports a tested color-managed path. Source HDR metadata
              is never attached to an SDR model output.
            </span>
          </div>

          {preflightChecks.length === 0 ? (
            <div className="nirmal-upscale-empty" aria-live="polite">
              No backend preflight checks reported yet. Media probe and SDR BT.709 verification
              remain pending until the core v2 backend probes your inputs.
            </div>
          ) : (
            <ul className="nirmal-upscale-check-list" aria-live="polite">
              {preflightChecks.map((check) => (
                <li key={check.id} className="nirmal-upscale-check-row">
                  <div className="nirmal-upscale-check-copy">
                    <div className="nirmal-upscale-check-title">{check.label}</div>
                    <div className="nirmal-upscale-check-detail">{check.detail}</div>
                  </div>
                  <span
                    className={`nirmal-upscale-badge ${STATUS_BADGE_CLASS[check.status]}`}
                  >
                    <span className="nirmal-upscale-dot" aria-hidden="true" />
                    {check.status}
                  </span>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>
    </section>
  );
}
