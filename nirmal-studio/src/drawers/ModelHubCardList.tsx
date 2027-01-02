import { formatByteSize, isModelDownloading, type HubModelEntry } from '../lib/modelHubClient'
import { modelGuideKey } from '../lib/studioGuidance'
import { InfoTip } from '../components/InfoTip'

const CLEANUP = "Move or remove that model's folder and download again."

const REASON_NOTES: Record<string, string> = {
  discovered_in_unadopted_root: 'Weights found on this PC. Click Adopt Local Weights to use them without downloading again.',
  root_not_adopted: 'Weights were found in an external folder that has not been adopted yet.',
  diffusion_runtime_not_installed: 'This version of Nirmal cannot run this model yet, so downloading it will not enable it.',
  no_v2_runtime_binding: 'This version of Nirmal cannot run this model yet.',
  no_pinned_artifacts: 'No verified download source is published for this model yet.',
  detector_missing: 'The RF-DETR detector is missing. Download RF-DETR Seg Medium first.',
  hf_token_required: 'This gated model requires a Hugging Face token. Save a token above and retry.',
  unverified_license: 'No verified license metadata, so in-app download is blocked.',
  download_unsupported: 'No pinned HTTPS download source with a verified SHA-256.',
  hash_mismatch: `The download did not match the pinned SHA-256. ${CLEANUP}`,
  artifact_hash_mismatch: `A file in the weights folder failed its SHA-256 check. ${CLEANUP}`,
  size_mismatch: `A file in the weights folder has the wrong size. ${CLEANUP}`,
  verification_failed: `The downloaded files did not pass verification. ${CLEANUP}`,
  destination_exists: `A different file already exists at the destination. ${CLEANUP}`,
  download_failed: 'The download failed. Check your network connection and retry.',
  download_in_progress: 'A download for this model is already running.',
  io_error: 'A disk read or write error occurred. Check free space and folder permissions.',
  cancelled: 'The download was cancelled.',
  dependency_missing: 'Verified on disk, but the required Python runtime packages are not installed.',
  not_installed: 'Not installed yet.',
}

export function describeReason(code: string | null, detail: string | null): string | null {
  const known = code ? REASON_NOTES[code] : undefined
  if (known) return known
  if (detail && detail !== code) return detail
  return code ? `Status note: ${code}` : null
}

/** Status text for an active download. Unknown total (W6-UI-03) shows no fake percent. */
export function describeDownloadStatus(model: Pick<HubModelEntry, 'download_state' | 'download_percent' | 'download_indeterminate' | 'download_bytes_done'>): string {
  const verb = model.download_state === 'verifying' ? 'Verifying' : 'Downloading'
  if (model.download_indeterminate !== true) return `${verb} ${Math.round(model.download_percent)}%`
  const done = model.download_bytes_done
  return done ? `${verb}… ${formatByteSize(done)} downloaded` : `${verb}…`
}

export function isNonCommercial(model: Pick<HubModelEntry, 'license_label' | 'license_id'>): boolean {
  return /non-?commercial|(^|-)nc(-|$)/i.test(`${model.license_label} ${model.license_id ?? ''}`)
}

// The hub reports the machine-readable code in `reason`; `reason_code` is only a fallback.
export const needsAdoption = (model: Pick<HubModelEntry, 'reason' | 'reason_code'>): boolean =>
  (model.reason ?? model.reason_code) === 'discovered_in_unadopted_root'

export interface ModelHubCardListProps {
  models: readonly HubModelEntry[]
  busyId: string | null
  onDownload: (model: HubModelEntry) => void
  onCancel: (model: HubModelEntry) => void
  onAdopt: (model: HubModelEntry) => void
}

export function ModelHubCardList({ models, busyId, onDownload, onCancel, onAdopt }: ModelHubCardListProps) {
  if (models.length === 0) return <p className="op-hub-note">No models to show in this category.</p>
  return (
    <ul className="op-hub-list">
      {models.map((model) => {
        const downloading = isModelDownloading(model)
        const guideKey = modelGuideKey(model.model_id)
        const failed = model.download_state === 'failed' || model.download_state === 'cancelled'
        const adopt = needsAdoption(model) && model.local_path !== null
        const status = model.ready ? 'Ready'
          : downloading ? describeDownloadStatus(model)
            : model.installed ? 'Installed · not ready' : 'Not installed'
        const note = failed
          ? describeReason(model.download_reason_code, model.download_reason) ?? 'Check the Live Terminal for details and retry.'
          : model.ready ? null : describeReason(model.reason ?? model.reason_code, null)
        return (
          <li key={model.model_id} className="op-hub-card">
            <div className="op-hub-card-head">
              <span className="op-info-host"><strong>{model.display_name}</strong>{guideKey ? <InfoTip info={guideKey} /> : null}</span>
              <span className="op-hub-status" data-ready={model.ready}>{status}</span>
            </div>
            <div className="op-hub-badges">
              <span data-warning={isNonCommercial(model) || model.requires_hf_token}>{model.license_label}</span>
              <span>{model.size_label}</span>
              <span>{model.verified ? 'SHA-256 verified' : 'Not verified'}</span>
            </div>
            {model.description ? <p className="op-hub-note">{model.description}</p> : null}
            {downloading ? (
              <progress
                max={100}
                value={model.download_indeterminate === true ? undefined : model.download_percent}
                aria-label={`${model.display_name} download progress`}
              />
            ) : null}
            {note ? <p className="op-hub-note" data-error={failed}>{note}</p> : null}
            <div className="op-hub-actions">
              {downloading ? (
                <button type="button" onClick={() => onCancel(model)}>Cancel</button>
              ) : adopt ? (
                <button type="button" disabled={busyId !== null} onClick={() => onAdopt(model)}>
                  {busyId === model.model_id ? 'Verifying…' : 'Adopt Local Weights'}
                </button>
              ) : !model.installed && model.download_supported ? (
                <button type="button" disabled={busyId !== null} onClick={() => onDownload(model)}>{failed ? 'Retry download' : 'Download'}</button>
              ) : null}
              {model.source_links.map((link) => (
                <a key={link.href} href={link.href} target="_blank" rel="noreferrer">{link.label}</a>
              ))}
            </div>
          </li>
        )
      })}
    </ul>
  )
}
