import { useEffect, useId, useState } from 'react'
import type {
  ArtifactCatalogType,
  ArtifactDetectedType,
  ArtifactSampleReport,
} from '../lib/upscaleApiV2'

export interface ArtifactTypePickerModalProps {
  /** 'inline' renders an expandable card in the restoration workspace; 'modal' renders a slide-over dialog. */
  variant?: 'inline' | 'modal'
  /** Controls visibility when variant="modal". Ignored when variant="inline". */
  open?: boolean
  /** Initial expanded state when variant="inline". */
  defaultExpanded?: boolean
  report: ArtifactSampleReport | null
  loading: boolean
  error: string | null
  /** null means all default/detected types are active (no explicit filter). */
  selectedTypes: string[] | null
  onChangeSelectedTypes: (next: string[] | null) => void
  onSampleFrames: (options?: { numSamples?: number; seed?: number }) => void
  onApply?: () => void
  onClose?: () => void
  disabled?: boolean
}

export function formatArtifactTimestamp(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '00:00.0'
  const totalTenths = Math.round(seconds * 10)
  const mins = Math.floor(totalTenths / 600)
  const secs = Math.floor((totalTenths % 600) / 10)
  const tenths = totalTenths % 10
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}.${tenths}`
}

export function formatDurationMmSs(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '00:00'
  const totalSeconds = Math.round(seconds)
  const hours = Math.floor(totalSeconds / 3600)
  const mins = Math.floor((totalSeconds % 3600) / 60)
  const secs = totalSeconds % 60
  if (hours > 0) {
    return `${String(hours).padStart(2, '0')}:${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`
  }
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`
}

export function resolveSelectedArtifactIds(
  report: ArtifactSampleReport | null,
  selectedTypes: string[] | null,
): Set<string> {
  if (selectedTypes !== null) {
    return new Set(selectedTypes)
  }
  if (!report) return new Set()
  const defaults = report.detected_types
    .filter((entry) => entry.default_selected)
    .map((entry) => entry.id)
  if (defaults.length > 0) return new Set(defaults)
  return new Set(report.detected_types.map((entry) => entry.id))
}

export function toggleArtifactTypeId(
  report: ArtifactSampleReport | null,
  selectedTypes: string[] | null,
  id: string,
  checked: boolean,
): string[] {
  const next = resolveSelectedArtifactIds(report, selectedTypes)
  if (checked) next.add(id)
  else next.delete(id)
  return [...next]
}

function nextRandomSeed(): number {
  return Math.floor(Math.random() * 2_000_000_000) + 1
}

function DetectedArtifactCard({
  item,
  checked,
  disabled,
  checkboxId,
  onToggle,
}: {
  item: ArtifactDetectedType
  checked: boolean
  disabled: boolean
  checkboxId: string
  onToggle: (checked: boolean) => void
}) {
  const [activeFrameIdx, setActiveFrameIdx] = useState(0)
  const safeIdx = activeFrameIdx < item.sample_frames.length ? activeFrameIdx : 0
  const activeFrame = item.sample_frames[safeIdx] ?? null
  const confidencePct = Math.round((activeFrame?.confidence ?? item.max_confidence) * 100)
  const maxConfidencePct = Math.round(item.max_confidence * 100)

  return (
    <div
      style={{
        display: 'grid',
        gap: 'var(--nrm-space-2)',
        padding: 'var(--nrm-space-2)',
        borderRadius: 'var(--nrm-radius-md)',
        border: checked ? '1px solid var(--nrm-accent)' : '1px solid var(--nrm-border)',
        background: checked ? 'var(--nrm-bg-raised)' : 'var(--nrm-bg-panel)',
      }}
    >
      <div
        style={{
          position: 'relative',
          aspectRatio: '16 / 10',
          borderRadius: 'var(--nrm-radius-sm)',
          overflow: 'hidden',
          background: 'var(--nrm-bg-matte)',
          border: '1px solid var(--nrm-border)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
        }}
      >
        {activeFrame?.crop_data_url ? (
          <img
            src={activeFrame.crop_data_url}
            alt={`${item.label} sample at ${formatArtifactTimestamp(activeFrame.timestamp_sec)}`}
            style={{ width: '100%', height: '100%', objectFit: 'contain', display: 'block' }}
          />
        ) : (
          <span style={{ fontSize: '0.75rem', color: 'var(--nrm-text-muted)' }}>No crop preview</span>
        )}
        {activeFrame && (
          <span
            style={{
              position: 'absolute',
              left: '6px',
              bottom: '6px',
              padding: '2px 6px',
              borderRadius: 'var(--nrm-radius-xs)',
              background: 'var(--nrm-hud-bg)',
              color: 'var(--nrm-viewer-text)',
              fontFamily: 'var(--nrm-font-mono)',
              fontSize: '0.6875rem',
            }}
          >
            {formatArtifactTimestamp(activeFrame.timestamp_sec)}
          </span>
        )}
        <span
          style={{
            position: 'absolute',
            right: '6px',
            top: '6px',
            padding: '2px 6px',
            borderRadius: 'var(--nrm-radius-xs)',
            background: 'var(--nrm-hud-bg)',
            color: 'var(--nrm-accent)',
            fontFamily: 'var(--nrm-font-mono)',
            fontSize: '0.6875rem',
          }}
        >
          {confidencePct}%
        </span>
      </div>

      {item.sample_frames.length > 1 && (
        <div
          role="group"
          aria-label={`Sample frames for ${item.label}`}
          style={{ display: 'flex', gap: '4px', overflowX: 'auto' }}
        >
          {item.sample_frames.map((frame, index) => (
            <button
              key={`${item.id}-${frame.frame_index}-${index}`}
              type="button"
              onClick={() => setActiveFrameIdx(index)}
              aria-pressed={index === safeIdx}
              style={{
                minHeight: '22px',
                padding: '2px 6px',
                fontSize: '0.6875rem',
                fontFamily: 'var(--nrm-font-mono)',
                borderRadius: 'var(--nrm-radius-xs)',
                border: index === safeIdx ? '1px solid var(--nrm-accent)' : '1px solid var(--nrm-border)',
                background: index === safeIdx ? 'var(--nrm-bg-panel)' : 'transparent',
                color: 'var(--nrm-text-primary)',
              }}
            >
              {formatArtifactTimestamp(frame.timestamp_sec)}
            </button>
          ))}
        </div>
      )}

      <label
        htmlFor={checkboxId}
        style={{
          display: 'grid',
          gridTemplateColumns: 'auto 1fr',
          gap: 'var(--nrm-space-2)',
          alignItems: 'start',
          cursor: disabled ? 'not-allowed' : 'pointer',
        }}
      >
        <input
          id={checkboxId}
          type="checkbox"
          checked={checked}
          disabled={disabled}
          onChange={(event) => onToggle(event.currentTarget.checked)}
          style={{ marginTop: '2px' }}
        />
        <span style={{ display: 'grid', gap: '2px', minWidth: 0 }}>
          <span
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: '6px',
              flexWrap: 'wrap',
            }}
          >
            <strong style={{ fontSize: '0.8125rem', color: 'var(--nrm-text-primary)' }}>{item.label}</strong>
            <span
              style={{
                padding: '1px 6px',
                borderRadius: 'var(--nrm-radius-pill)',
                border: '1px solid var(--nrm-border)',
                fontSize: '0.6875rem',
                color: 'var(--nrm-text-muted)',
                textTransform: 'uppercase',
              }}
            >
              {item.category}
            </span>
          </span>
          <span style={{ fontSize: '0.75rem', color: 'var(--nrm-text-muted)', lineHeight: 1.35 }}>
            {item.description}
          </span>
          <span
            style={{
              fontSize: '0.6875rem',
              fontFamily: 'var(--nrm-font-mono)',
              color: 'var(--nrm-text-muted)',
            }}
          >
            {item.count} {item.count === 1 ? 'detection' : 'detections'} · max {maxConfidencePct}%
          </span>
        </span>
      </label>
    </div>
  )
}

export function ArtifactTypePickerModal({
  variant = 'inline',
  open = true,
  defaultExpanded = true,
  report,
  loading,
  error,
  selectedTypes,
  onChangeSelectedTypes,
  onSampleFrames,
  onApply,
  onClose,
  disabled = false,
}: ArtifactTypePickerModalProps) {
  const uid = useId()
  const [expanded, setExpanded] = useState(defaultExpanded)

  useEffect(() => {
    if (variant !== 'modal' || !open || !onClose) return
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [variant, open, onClose])

  if (variant === 'modal' && !open) return null

  const detectedTypes = report?.detected_types ?? []
  const detectedIds = new Set(detectedTypes.map((entry) => entry.id))
  const otherCatalogTypes: ArtifactCatalogType[] = (report?.all_catalog_types ?? []).filter(
    (entry) => !detectedIds.has(entry.id),
  )
  const effectiveSelected = resolveSelectedArtifactIds(report, selectedTypes)
  const selectedCount = effectiveSelected.size

  const handleToggle = (id: string, checked: boolean) => {
    onChangeSelectedTypes(toggleArtifactTypeId(report, selectedTypes, id, checked))
  }

  const handleSelectAllDetected = () => {
    onChangeSelectedTypes(detectedTypes.map((entry) => entry.id))
  }

  const handleSelectAllTypes = () => {
    const allIds = (report?.all_catalog_types ?? []).map((entry) => entry.id)
    const fallbackIds = detectedTypes.map((entry) => entry.id)
    onChangeSelectedTypes(allIds.length > 0 ? allIds : fallbackIds)
  }

  const handleClear = () => {
    onChangeSelectedTypes([])
  }

  const handleConfirm = () => {
    onApply?.()
    if (variant === 'modal') {
      onClose?.()
    }
  }

  const sampleSummary = report
    ? `Sampled ${report.sampled_frame_count} random frames across ${formatDurationMmSs(report.duration_sec)}`
    : loading
      ? 'Sampling random frames across video…'
      : 'Sample random frames to detect blur and mosaic types in this video.'

  const body = (
    <div style={{ display: 'grid', gap: 'var(--nrm-space-3)' }}>
      <div
        style={{
          display: 'grid',
          gap: 'var(--nrm-space-2)',
          padding: 'var(--nrm-space-2)',
          borderRadius: 'var(--nrm-radius-sm)',
          background: 'var(--nrm-bg-matte)',
          border: '1px solid var(--nrm-border)',
        }}
      >
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 'var(--nrm-space-2)',
            flexWrap: 'wrap',
          }}
        >
          <span style={{ fontSize: '0.75rem', color: 'var(--nrm-text-primary)', fontFamily: 'var(--nrm-font-mono)' }}>
            {sampleSummary}
          </span>
          <button
            type="button"
            disabled={disabled || loading}
            onClick={() => onSampleFrames({ seed: nextRandomSeed() })}
            style={{
              minHeight: '28px',
              padding: '4px 10px',
              borderRadius: 'var(--nrm-radius-sm)',
              border: '1px solid var(--nrm-accent)',
              background: 'var(--nrm-bg-raised)',
              color: 'var(--nrm-accent)',
              fontSize: '0.75rem',
              fontWeight: 600,
            }}
          >
            {loading ? 'Sampling…' : 'Sample Random Frames'}
          </button>
        </div>

        <div style={{ display: 'flex', gap: '6px', flexWrap: 'wrap', alignItems: 'center' }}>
          <button
            type="button"
            disabled={disabled || detectedTypes.length === 0}
            onClick={handleSelectAllDetected}
            style={{
              minHeight: '26px',
              padding: '2px 8px',
              borderRadius: 'var(--nrm-radius-sm)',
              border: '1px solid var(--nrm-border)',
              background: 'var(--nrm-bg-panel)',
              color: 'var(--nrm-text-primary)',
              fontSize: '0.75rem',
            }}
          >
            Select All Detected
          </button>
          <button
            type="button"
            disabled={disabled || (!report || (report.all_catalog_types.length === 0 && detectedTypes.length === 0))}
            onClick={handleSelectAllTypes}
            style={{
              minHeight: '26px',
              padding: '2px 8px',
              borderRadius: 'var(--nrm-radius-sm)',
              border: '1px solid var(--nrm-border)',
              background: 'var(--nrm-bg-panel)',
              color: 'var(--nrm-text-primary)',
              fontSize: '0.75rem',
            }}
          >
            Select All Types
          </button>
          <button
            type="button"
            disabled={disabled}
            onClick={handleClear}
            style={{
              minHeight: '26px',
              padding: '2px 8px',
              borderRadius: 'var(--nrm-radius-sm)',
              border: '1px solid var(--nrm-border)',
              background: 'transparent',
              color: 'var(--nrm-text-muted)',
              fontSize: '0.75rem',
            }}
          >
            Clear
          </button>
          <span
            style={{
              marginLeft: 'auto',
              padding: '2px 8px',
              borderRadius: 'var(--nrm-radius-pill)',
              border: '1px solid var(--nrm-border)',
              background: 'var(--nrm-bg-panel)',
              color: 'var(--nrm-success)',
              fontSize: '0.6875rem',
            }}
          >
            Unselected blur/mosaic types are skipped during restoration
          </span>
        </div>
      </div>

      {error && (
        <p
          role="alert"
          style={{
            margin: 0,
            padding: 'var(--nrm-space-2)',
            borderRadius: 'var(--nrm-radius-sm)',
            border: '1px solid var(--nrm-danger)',
            color: 'var(--nrm-danger)',
            fontSize: '0.75rem',
          }}
        >
          {error}
        </p>
      )}

      {report?.summary_message && (
        <p style={{ margin: 0, fontSize: '0.75rem', color: 'var(--nrm-text-muted)' }}>
          {report.summary_message}
        </p>
      )}

      {detectedTypes.length > 0 ? (
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: variant === 'modal'
              ? 'repeat(auto-fill, minmax(220px, 1fr))'
              : 'repeat(auto-fill, minmax(180px, 1fr))',
            gap: 'var(--nrm-space-2)',
          }}
        >
          {detectedTypes.map((item) => (
            <DetectedArtifactCard
              key={item.id}
              item={item}
              checked={effectiveSelected.has(item.id)}
              disabled={disabled}
              checkboxId={`${uid}-det-${item.id}`}
              onToggle={(checked) => handleToggle(item.id, checked)}
            />
          ))}
        </div>
      ) : report && !loading ? (
        <p style={{ margin: 0, fontSize: '0.75rem', color: 'var(--nrm-text-muted)' }}>
          No blur or mosaic types were detected in the sampled frames. Re-sample random frames or expand the full catalog below to include types manually.
        </p>
      ) : null}

      {otherCatalogTypes.length > 0 && (
        <details
          style={{
            border: '1px solid var(--nrm-border)',
            borderRadius: 'var(--nrm-radius-sm)',
            padding: 'var(--nrm-space-2)',
            background: 'var(--nrm-bg-panel)',
          }}
        >
          <summary style={{ cursor: 'pointer', fontSize: '0.75rem', fontWeight: 600, color: 'var(--nrm-text-primary)' }}>
            Other Supported Blur &amp; Mosaic Types (Not Seen in Sample) ({otherCatalogTypes.length})
          </summary>
          <div style={{ display: 'grid', gap: 'var(--nrm-space-2)', marginTop: 'var(--nrm-space-2)' }}>
            {otherCatalogTypes.map((entry) => {
              const checkboxId = `${uid}-cat-${entry.id}`
              const checked = effectiveSelected.has(entry.id)
              return (
                <label
                  key={entry.id}
                  htmlFor={checkboxId}
                  style={{
                    display: 'grid',
                    gridTemplateColumns: 'auto 1fr auto',
                    gap: 'var(--nrm-space-2)',
                    alignItems: 'start',
                    padding: '6px',
                    borderRadius: 'var(--nrm-radius-xs)',
                    border: checked ? '1px solid var(--nrm-accent)' : '1px solid var(--nrm-border)',
                    cursor: disabled ? 'not-allowed' : 'pointer',
                  }}
                >
                  <input
                    id={checkboxId}
                    type="checkbox"
                    checked={checked}
                    disabled={disabled}
                    onChange={(event) => handleToggle(entry.id, event.currentTarget.checked)}
                  />
                  <span style={{ display: 'grid', gap: '2px' }}>
                    <strong style={{ fontSize: '0.75rem', color: 'var(--nrm-text-primary)' }}>{entry.label}</strong>
                    <span style={{ fontSize: '0.6875rem', color: 'var(--nrm-text-muted)' }}>{entry.description}</span>
                  </span>
                  <span
                    style={{
                      padding: '1px 6px',
                      borderRadius: 'var(--nrm-radius-pill)',
                      border: '1px solid var(--nrm-border)',
                      fontSize: '0.6875rem',
                      color: 'var(--nrm-text-muted)',
                      textTransform: 'uppercase',
                    }}
                  >
                    {entry.category}
                  </span>
                </label>
              )
            })}
          </div>
        </details>
      )}

      {(onApply || variant === 'modal') && (
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            gap: 'var(--nrm-space-2)',
            paddingTop: 'var(--nrm-space-2)',
            borderTop: '1px solid var(--nrm-border)',
          }}
        >
          <span style={{ fontSize: '0.75rem', color: 'var(--nrm-text-muted)', fontFamily: 'var(--nrm-font-mono)' }}>
            {selectedTypes === null
              ? 'Default: all detected types active'
              : `${selectedCount} ${selectedCount === 1 ? 'type' : 'types'} selected`}
          </span>
          <div style={{ display: 'flex', gap: 'var(--nrm-space-2)' }}>
            {variant === 'modal' && onClose && (
              <button
                type="button"
                onClick={onClose}
                style={{
                  minHeight: '30px',
                  padding: '4px 12px',
                  borderRadius: 'var(--nrm-radius-sm)',
                  border: '1px solid var(--nrm-border)',
                  background: 'transparent',
                  color: 'var(--nrm-text-primary)',
                  fontSize: '0.75rem',
                }}
              >
                Close
              </button>
            )}
            <button
              type="button"
              disabled={disabled}
              onClick={handleConfirm}
              style={{
                minHeight: '30px',
                padding: '4px 14px',
                borderRadius: 'var(--nrm-radius-sm)',
                border: '1px solid var(--nrm-accent)',
                background: 'var(--nrm-accent)',
                color: 'var(--nrm-on-accent)',
                fontSize: '0.75rem',
                fontWeight: 600,
              }}
            >
              Apply Selection
            </button>
          </div>
        </div>
      )}
    </div>
  )

  if (variant === 'modal') {
    const titleId = `${uid}-modal-title`
    return (
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        onClick={(event) => {
          if (event.target === event.currentTarget) onClose?.()
        }}
        style={{
          position: 'fixed',
          inset: 0,
          zIndex: 60,
          display: 'flex',
          justifyContent: 'flex-end',
          background: 'var(--nrm-hud-bg)',
        }}
      >
        <div
          style={{
            width: 'min(640px, 95vw)',
            height: '100%',
            overflowY: 'auto',
            padding: 'var(--nrm-space-4)',
            background: 'var(--nrm-bg-app)',
            borderLeft: '1px solid var(--nrm-border-strong)',
            boxShadow: 'var(--nrm-shadow-popover)',
            display: 'grid',
            alignContent: 'start',
            gap: 'var(--nrm-space-3)',
          }}
        >
          <header
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              gap: 'var(--nrm-space-2)',
              borderBottom: '1px solid var(--nrm-border)',
              paddingBottom: 'var(--nrm-space-2)',
            }}
          >
            <div>
              <p
                style={{
                  margin: 0,
                  fontSize: '0.6875rem',
                  letterSpacing: '0.06em',
                  textTransform: 'uppercase',
                  color: 'var(--nrm-text-muted)',
                }}
              >
                SELECTIVE BLUR &amp; MOSAIC PICKER
              </p>
              <h2 id={titleId} style={{ margin: '2px 0 0', fontSize: '1rem', color: 'var(--nrm-text-primary)' }}>
                Detected Blurs &amp; Mosaics
              </h2>
            </div>
            {onClose && (
              <button
                type="button"
                aria-label="Close Detected Blurs & Mosaics picker"
                onClick={onClose}
                style={{
                  minHeight: '28px',
                  padding: '2px 10px',
                  borderRadius: 'var(--nrm-radius-sm)',
                  border: '1px solid var(--nrm-border)',
                  background: 'var(--nrm-bg-panel)',
                  color: 'var(--nrm-text-primary)',
                  fontSize: '0.75rem',
                }}
              >
                Close
              </button>
            )}
          </header>
          {body}
        </div>
      </div>
    )
  }

  return (
    <section
      aria-label="Detected Blurs & Mosaics"
      style={{
        display: 'grid',
        gap: 'var(--nrm-space-2)',
        padding: 'var(--nrm-space-2)',
        borderRadius: 'var(--nrm-radius-md)',
        border: '1px solid var(--nrm-border)',
        background: 'var(--nrm-bg-panel)',
      }}
    >
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 'var(--nrm-space-2)',
        }}
      >
        <div style={{ display: 'grid', gap: '2px' }}>
          <strong style={{ fontSize: '0.8125rem', color: 'var(--nrm-text-primary)' }}>
            Detected Blurs &amp; Mosaics
          </strong>
          <span style={{ fontSize: '0.6875rem', color: 'var(--nrm-text-muted)' }}>
            {loading
              ? 'Sampling video frames…'
              : report
                ? `${detectedTypes.length} detected · ${selectedTypes === null ? 'all detected active' : `${selectedCount} selected`}`
                : 'Sample video to target specific blur/mosaic types'}
          </span>
        </div>
        <button
          type="button"
          aria-expanded={expanded}
          onClick={() => setExpanded((prev) => !prev)}
          style={{
            minHeight: '26px',
            padding: '2px 8px',
            borderRadius: 'var(--nrm-radius-sm)',
            border: '1px solid var(--nrm-border)',
            background: 'var(--nrm-bg-raised)',
            color: 'var(--nrm-text-primary)',
            fontSize: '0.75rem',
          }}
        >
          {expanded ? 'Hide' : 'Configure'}
        </button>
      </div>
      {expanded && body}
    </section>
  )
}
