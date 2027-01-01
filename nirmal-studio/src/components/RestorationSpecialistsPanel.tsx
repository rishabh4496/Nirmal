import { useId, useRef, type KeyboardEvent } from 'react'

export type PerformanceMode = 'turbo_trt' | 'balanced' | 'cinema'
export type FaceEnhancementBackend = 'auto' | 'codeformer' | 'gfpgan'
export type BlurRestorationBackend = 'auto' | 'restormer_defocus' | 'restormer_motion' | 'off'
export type PriorDemosaicSensitivity = 'normal' | 'high'
export type IdentityAnchorMode = 'auto_closeups' | 'custom_reference'

export interface RestorationSpecialistsValue {
  performance_mode: PerformanceMode
  restore_general_enabled: boolean
  face_enhancement_enabled: boolean
  face_backend: FaceEnhancementBackend
  face_identity_lock_enabled: boolean
  allow_non_commercial_identity_models: boolean
  identity_anchor_mode: IdentityAnchorMode
  reference_face_path: string | null
  reference_face_preview_url?: string | null
  blur_backend?: BlurRestorationBackend
  prior_demosaic_sensitivity?: PriorDemosaicSensitivity
}

export type RestorationBlockerCode =
  | 'no_specialist_active'
  | 'identity_license_unaccepted'
  | 'cinema_ltx_unaccepted'
  | 'missing_reference_photo'

export interface RestorationBlocker {
  code: RestorationBlockerCode
  message: string
}

export interface RestorationGpuReadiness {
  ready?: boolean
  label: string
  detail?: string | null
  trtAvailable?: boolean | null
}

export interface RestorationSpecialistsPanelProps {
  value: RestorationSpecialistsValue
  onChange: (next: RestorationSpecialistsValue) => void
  ltxAcknowledged?: boolean
  onPickReferenceFace?: () => void
  onRemoveReferenceFace?: () => void
  gpuReadiness?: RestorationGpuReadiness | null
  disabled?: boolean
}

interface PerformanceModeOption {
  value: PerformanceMode
  label: string
  shortLabel: string
  hint: string
}

interface IdentityAnchorOption {
  value: IdentityAnchorMode
  label: string
  hint: string
}

const PERFORMANCE_MODE_OPTIONS: readonly PerformanceModeOption[] = [
  {
    value: 'turbo_trt',
    label: 'Turbo GPU/TRT',
    shortLabel: 'Turbo TRT',
    hint: 'Fastest local pass. Uses TensorRT when available, otherwise CUDA.',
  },
  {
    value: 'balanced',
    label: 'Balanced Hybrid',
    shortLabel: 'Balanced',
    hint: 'Recommended balance of speed, sharpness, and temporal stability.',
  },
  {
    value: 'cinema',
    label: 'Cinema LTX',
    shortLabel: 'Cinema LTX',
    hint: 'Highest-detail LTX diffusion pass. Slower and requires §2.2 opt-in.',
  },
]

const PERFORMANCE_MODE_VALUES: readonly PerformanceMode[] = PERFORMANCE_MODE_OPTIONS.map(
  (option) => option.value,
)

const IDENTITY_ANCHOR_OPTIONS: readonly IdentityAnchorOption[] = [
  {
    value: 'auto_closeups',
    label: 'Auto from close-ups',
    hint: 'Selects clear frontal frames automatically from this video.',
  },
  {
    value: 'custom_reference',
    label: 'Custom Reference Photo',
    hint: 'Locks identity to a local portrait photo you pick.',
  },
]

const IDENTITY_ANCHOR_VALUES: readonly IdentityAnchorMode[] = IDENTITY_ANCHOR_OPTIONS.map(
  (option) => option.value,
)

export const DEFAULT_RESTORATION_SPECIALISTS: RestorationSpecialistsValue = {
  performance_mode: 'balanced',
  restore_general_enabled: true,
  face_enhancement_enabled: false,
  face_backend: 'gfpgan',
  face_identity_lock_enabled: false,
  allow_non_commercial_identity_models: false,
  identity_anchor_mode: 'auto_closeups',
  reference_face_path: null,
  reference_face_preview_url: null,
}

export function updateRestorationSpecialists(
  current: RestorationSpecialistsValue,
  patch: Partial<RestorationSpecialistsValue>,
): RestorationSpecialistsValue {
  const next: RestorationSpecialistsValue = {
    ...current,
    ...patch,
  }
  if (!next.face_identity_lock_enabled) {
    next.allow_non_commercial_identity_models = false
  }
  return next
}

function hasNonEmptyPath(path: string | null | undefined): boolean {
  return typeof path === 'string' && path.trim().length > 0
}

function extractFileName(path: string): string {
  const segments = path.split(/[\\/]/)
  return segments[segments.length - 1] || path
}

export function getRestorationBlockers(
  value: RestorationSpecialistsValue,
  ltxAcknowledged = false,
): RestorationBlocker[] {
  const blockers: RestorationBlocker[] = []

  if (
    !value.restore_general_enabled
    && !value.face_enhancement_enabled
    && !value.face_identity_lock_enabled
  ) {
    blockers.push({
      code: 'no_specialist_active',
      message: 'Enable at least one restoration specialist to run Demosaic.',
    })
  }

  if (value.face_identity_lock_enabled && !value.allow_non_commercial_identity_models) {
    blockers.push({
      code: 'identity_license_unaccepted',
      message:
        'Accept the non-commercial opt-in for InsightFace ArcFace, HyperSwap 1a (ResearchRAIL), and XSeg 3 (GPL-3.0) to use Face Identity Lock.',
    })
  }

  if (value.performance_mode === 'cinema' && !ltxAcknowledged) {
    blockers.push({
      code: 'cinema_ltx_unaccepted',
      message: 'Acknowledge LTX-2.x Non-Commercial §2.2 terms before running Cinema LTX.',
    })
  }

  if (
    value.face_identity_lock_enabled
    && value.identity_anchor_mode === 'custom_reference'
    && !hasNonEmptyPath(value.reference_face_path)
  ) {
    blockers.push({
      code: 'missing_reference_photo',
      message: 'Select a reference face photo or switch Identity Anchor to Auto from close-ups.',
    })
  }

  return blockers
}

export function formatRestorationSummary(value: RestorationSpecialistsValue): string {
  const parts: string[] = []
  if (value.restore_general_enabled) {
    parts.push('Mosaic')
  }
  if (value.face_enhancement_enabled) {
    if (value.face_identity_lock_enabled) {
      parts.push('Face')
    } else if (value.face_backend === 'gfpgan') {
      parts.push('Face (GFPGAN)')
    } else if (value.face_backend === 'codeformer') {
      parts.push('Face (CodeFormer)')
    } else {
      parts.push('Face (Auto)')
    }
  }
  if (value.face_identity_lock_enabled) {
    parts.push('ID Lock')
  }

  if (parts.length === 0) {
    return 'No specialist active'
  }

  const modeOption = PERFORMANCE_MODE_OPTIONS.find(
    (option) => option.value === value.performance_mode,
  )
  const modeLabel = modeOption?.shortLabel ?? 'Balanced'
  return `${modeLabel} · ${parts.join(' + ')}`
}

export function getNextRadioValue<T extends string>(
  options: readonly T[],
  current: T,
  key: string,
): T | null {
  if (options.length === 0) return null
  const currentIndex = Math.max(0, options.indexOf(current))
  switch (key) {
    case 'ArrowRight':
    case 'ArrowDown':
      return options[(currentIndex + 1) % options.length] ?? null
    case 'ArrowLeft':
    case 'ArrowUp':
      return options[(currentIndex - 1 + options.length) % options.length] ?? null
    case 'Home':
      return options[0] ?? null
    case 'End':
      return options[options.length - 1] ?? null
    default:
      return null
  }
}

function AlertIcon() {
  return (
    <svg
      width="14"
      height="14"
      viewBox="0 0 20 20"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.75}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className="nrm-restoration-icon"
    >
      <path d="M10 3 2.5 16.5h15L10 3Z" />
      <path d="M10 8v4" />
      <path d="M10 14.25h.01" />
    </svg>
  )
}

function PortraitPlaceholderIcon() {
  return (
    <svg
      width="44"
      height="44"
      viewBox="0 0 44 44"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.75}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className="nrm-restoration-thumb-placeholder"
    >
      <circle cx="22" cy="17" r="6" />
      <path d="M12 33c1.8-5.2 5.4-7.5 10-7.5s8.2 2.3 10 7.5" />
    </svg>
  )
}

function ShieldNoteIcon() {
  return (
    <svg
      width="14"
      height="14"
      viewBox="0 0 20 20"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.75}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className="nrm-restoration-icon"
    >
      <path d="M10 2.5 16 5v5c0 4-2.6 6.4-6 7.5-3.4-1.1-6-3.5-6-7.5V5l6-2.5Z" />
      <path d="M10 7.5v3.5" />
      <path d="M10 13.5h.01" />
    </svg>
  )
}

export function RestorationSpecialistsPanel({
  value,
  onChange,
  ltxAcknowledged = false,
  onPickReferenceFace,
  onRemoveReferenceFace,
  gpuReadiness = null,
  disabled = false,
}: RestorationSpecialistsPanelProps) {
  const uid = useId()
  const perfRefs = useRef<Partial<Record<PerformanceMode, HTMLButtonElement | null>>>({})
  const anchorRefs = useRef<Partial<Record<IdentityAnchorMode, HTMLButtonElement | null>>>({})

  const ids = {
    modeHint: `${uid}-mode-hint`,
    generalCheck: `${uid}-general-check`,
    blurBackend: `${uid}-blur-backend`,
    priorSensitivity: `${uid}-prior-sensitivity`,
    faceCheck: `${uid}-face-check`,
    faceBackend: `${uid}-face-backend`,
    faceBackendHint: `${uid}-face-backend-hint`,
    identityCheck: `${uid}-identity-check`,
    identityOptIn: `${uid}-identity-optin`,
    anchorHint: `${uid}-anchor-hint`,
  }

  const patch = (nextPatch: Partial<RestorationSpecialistsValue>) => {
    onChange(updateRestorationSpecialists(value, nextPatch))
  }

  const blockers = getRestorationBlockers(value, ltxAcknowledged)
  const noSpecialistActive = blockers.some((blocker) => blocker.code === 'no_specialist_active')
  const summaryText = formatRestorationSummary(value)
  const activeMode =
    PERFORMANCE_MODE_OPTIONS.find((option) => option.value === value.performance_mode)
    ?? PERFORMANCE_MODE_OPTIONS[1]!
  const activeAnchor =
    IDENTITY_ANCHOR_OPTIONS.find((option) => option.value === value.identity_anchor_mode)
    ?? IDENTITY_ANCHOR_OPTIONS[0]!
  const activePerformanceIndex = PERFORMANCE_MODE_OPTIONS.findIndex(
    (option) => option.value === value.performance_mode,
  )
  const activeAnchorIndex = IDENTITY_ANCHOR_OPTIONS.findIndex(
    (option) => option.value === value.identity_anchor_mode,
  )
  const hasRefPath = hasNonEmptyPath(value.reference_face_path)
  const hasPreviewUrl = hasNonEmptyPath(value.reference_face_preview_url)
  const refFileName = hasRefPath ? extractFileName(value.reference_face_path!) : null

  const gpuDotState = gpuReadiness === null
    ? 'unknown'
    : gpuReadiness.ready
      ? 'ready'
      : 'warning'

  const handlePerfKeyDown = (event: KeyboardEvent<HTMLButtonElement>) => {
    const next = getNextRadioValue(PERFORMANCE_MODE_VALUES, value.performance_mode, event.key)
    if (!next) return
    event.preventDefault()
    if (!disabled) {
      patch({ performance_mode: next })
    }
    perfRefs.current[next]?.focus()
  }

  const handleAnchorKeyDown = (event: KeyboardEvent<HTMLButtonElement>) => {
    const next = getNextRadioValue(IDENTITY_ANCHOR_VALUES, value.identity_anchor_mode, event.key)
    if (!next) return
    event.preventDefault()
    if (!disabled) {
      patch({ identity_anchor_mode: next })
    }
    anchorRefs.current[next]?.focus()
  }

  const handleRemovePhoto = () => {
    onRemoveReferenceFace?.()
    patch({ reference_face_path: null, reference_face_preview_url: null })
  }

  return (
    <div className="nrm-restoration-panel" data-disabled={disabled ? 'true' : undefined}>
      <div className="nrm-restoration-readiness" role="status" aria-live="polite">
        <span className="nrm-restoration-readiness-main">
          <span
            className="nrm-restoration-dot"
            data-state={gpuDotState}
            aria-hidden="true"
          />
          <span className="nrm-restoration-readiness-label">
            {gpuReadiness ? gpuReadiness.label : 'Local GPU · Status unavailable'}
          </span>
        </span>
        {gpuReadiness?.detail && (
          <span className="nrm-restoration-readiness-detail">{gpuReadiness.detail}</span>
        )}
      </div>

      <div className="nrm-restoration-group">
        <div className="nrm-restoration-group-head">
          <span className="nrm-restoration-label">Performance mode</span>
          <span className="nrm-restoration-summary">{summaryText}</span>
        </div>

        <div
          role="group"
          aria-label="Performance mode"
          aria-describedby={ids.modeHint}
          className="nrm-restoration-radiogroup"
        >
          {PERFORMANCE_MODE_OPTIONS.map((option, index) => {
            const active = value.performance_mode === option.value
            return (
              <button
                key={option.value}
                ref={(el) => {
                  perfRefs.current[option.value] = el
                }}
                type="button"
                aria-pressed={active}
                tabIndex={active || (activePerformanceIndex < 0 && index === 0) ? 0 : -1}
                disabled={disabled}
                className="nrm-restoration-radio"
                onClick={() => patch({ performance_mode: option.value })}
                onKeyDown={handlePerfKeyDown}
              >
                {option.label}
              </button>
            )
          })}
        </div>

        <p id={ids.modeHint} className="nrm-restoration-hint" aria-live="polite">
          {activeMode.hint}
        </p>
      </div>

      <fieldset className="nrm-restoration-specialists" disabled={disabled}>
        <legend className="nrm-restoration-label">Restoration specialists</legend>

        <div className="nrm-restoration-item" data-active={value.restore_general_enabled ? 'true' : 'false'}>
          <label className="nrm-restoration-check-row" htmlFor={ids.generalCheck}>
            <span className="nrm-restoration-check-copy">
              <span className="nrm-restoration-item-title">General Mosaic &amp; Blur Restoration</span>
              <span className="nrm-restoration-item-desc">
                Reconstructs pixelated and smeared regions with kiyo-v4 or LTX.
              </span>
            </span>
            <span className="nrm-restoration-track-wrap">
              <input
                id={ids.generalCheck}
                type="checkbox"
                checked={value.restore_general_enabled}
                disabled={disabled}
                className="nrm-restoration-check-input"
                onChange={(event) => patch({ restore_general_enabled: event.currentTarget.checked })}
              />
              <span className="nrm-restoration-track" aria-hidden="true">
                <span className="nrm-restoration-thumb" />
              </span>
            </span>
          </label>
          {value.restore_general_enabled && (
            <div className="nrm-restoration-drawer">
              <label className="nrm-restoration-field" htmlFor={ids.blurBackend}>
                <span className="nrm-restoration-label">Blur restoration backend</span>
                <select
                  id={ids.blurBackend}
                  aria-label="Blur restoration backend"
                  value={value.blur_backend ?? 'auto'}
                  disabled={disabled}
                  className="nrm-restoration-select"
                  onChange={(event) => {
                    const nextBlur = event.currentTarget.value as BlurRestorationBackend
                    patch({ blur_backend: nextBlur })
                  }}
                >
                  <option value="auto">Auto (Guided Re-Anchor LTX for smudged patches + localized Restormer)</option>
                  <option value="restormer_defocus">Restormer Defocus Deblur (localized)</option>
                  <option value="restormer_motion">Restormer Motion Deblur (localized)</option>
                  <option value="off">Off (skip localized blur specialist)</option>
                </select>
              </label>
              <label className="nrm-restoration-field" htmlFor={ids.priorSensitivity}>
                <span className="nrm-restoration-label">Prior-demosaic sensitivity</span>
                <select
                  id={ids.priorSensitivity}
                  aria-label="Prior-demosaic sensitivity"
                  value={value.prior_demosaic_sensitivity ?? 'normal'}
                  disabled={disabled}
                  className="nrm-restoration-select"
                  onChange={(event) => {
                    const nextPrior = event.currentTarget.value as PriorDemosaicSensitivity
                    patch({ prior_demosaic_sensitivity: nextPrior })
                  }}
                >
                  <option value="normal">Normal</option>
                  <option value="high">High (catch faint prior-demosaic residue)</option>
                </select>
              </label>
            </div>
          )}
        </div>

        <div className="nrm-restoration-item" data-active={value.face_enhancement_enabled ? 'true' : 'false'}>
          <label className="nrm-restoration-check-row" htmlFor={ids.faceCheck}>
            <span className="nrm-restoration-check-copy">
              <span className="nrm-restoration-item-title">
                Face Enhancement
                <span className="nrm-restoration-tag">CodeFormer / GFPGAN</span>
              </span>
              <span className="nrm-restoration-item-desc">
                Refines facial detail inside restored regions.
              </span>
            </span>
            <span className="nrm-restoration-track-wrap">
              <input
                id={ids.faceCheck}
                type="checkbox"
                checked={value.face_enhancement_enabled}
                disabled={disabled}
                className="nrm-restoration-check-input"
                onChange={(event) => patch({ face_enhancement_enabled: event.currentTarget.checked })}
              />
              <span className="nrm-restoration-track" aria-hidden="true">
                <span className="nrm-restoration-thumb" />
              </span>
            </span>
          </label>

          {value.face_enhancement_enabled && (
            <div className="nrm-restoration-drawer">
              <label className="nrm-restoration-field" htmlFor={ids.faceBackend}>
                <span className="nrm-restoration-label">Face backend</span>
                <select
                  id={ids.faceBackend}
                  value={value.face_backend}
                  disabled={disabled}
                  aria-describedby={ids.faceBackendHint}
                  className="nrm-restoration-select"
                  onChange={(event) => {
                    const nextBackend = event.currentTarget.value as FaceEnhancementBackend
                    patch({ face_backend: nextBackend })
                  }}
                >
                  <option value="gfpgan">GFPGAN (Apache-2.0)</option>
                  <option value="codeformer">CodeFormer (Non-Commercial)</option>
                  <option value="auto">Auto (CodeFormer preferred)</option>
                </select>
              </label>
              <p id={ids.faceBackendHint} className="nrm-restoration-hint">
                {value.face_backend === 'codeformer'
                  ? 'CodeFormer weights are licensed for personal, non-commercial use.'
                  : value.face_backend === 'gfpgan'
                    ? 'Apache-2.0 permissive face restoration backend.'
                    : 'Prefers CodeFormer (Non-Commercial) when available locally, falling back to GFPGAN.'}
              </p>
            </div>
          )}
        </div>

        <div className="nrm-restoration-item" data-active={value.face_identity_lock_enabled ? 'true' : 'false'}>
          <label className="nrm-restoration-check-row" htmlFor={ids.identityCheck}>
            <span className="nrm-restoration-check-copy">
              <span className="nrm-restoration-item-title">
                Face Identity Lock
                <span className="nrm-restoration-tag">HyperSwap + XSeg</span>
              </span>
              <span className="nrm-restoration-item-desc">
                Maintains facial identity consistency across occluded spans.
              </span>
            </span>
            <span className="nrm-restoration-track-wrap">
              <input
                id={ids.identityCheck}
                type="checkbox"
                checked={value.face_identity_lock_enabled}
                disabled={disabled}
                className="nrm-restoration-check-input"
                onChange={(event) => patch({ face_identity_lock_enabled: event.currentTarget.checked })}
              />
              <span className="nrm-restoration-track" aria-hidden="true">
                <span className="nrm-restoration-thumb" />
              </span>
            </span>
          </label>

          {value.face_identity_lock_enabled && (
            <div className="nrm-restoration-drawer">
              <div
                role="note"
                aria-label="Face Identity Lock non-commercial license notice"
                className="nrm-restoration-license-note"
                data-accepted={value.allow_non_commercial_identity_models ? 'true' : 'false'}
              >
                <div className="nrm-restoration-license-head">
                  <ShieldNoteIcon />
                  <strong>Non-commercial model opt-in required</strong>
                </div>
                <p className="nrm-restoration-hint">
                  Uses local weights for InsightFace ArcFace (Non-Commercial), HyperSwap 1a (ResearchRAIL), and XSeg 3 (GPL-3.0). Turning Face Identity Lock off clears this acknowledgment.
                </p>
                <label className="nrm-restoration-optin-row" htmlFor={ids.identityOptIn}>
                  <input
                    id={ids.identityOptIn}
                    type="checkbox"
                    checked={value.allow_non_commercial_identity_models}
                    disabled={disabled}
                    className="nrm-restoration-optin-check"
                    onChange={(event) => patch({ allow_non_commercial_identity_models: event.currentTarget.checked })}
                  />
                  <span>
                    I accept these non-commercial, ResearchRAIL, and GPL-3.0 terms for local personal use.
                  </span>
                </label>
              </div>

              <div className="nrm-restoration-group">
                <span className="nrm-restoration-label">Identity anchor</span>
                <div
                  role="group"
                  aria-label="Identity anchor mode"
                  aria-describedby={ids.anchorHint}
                  className="nrm-restoration-anchor-group"
                >
                  {IDENTITY_ANCHOR_OPTIONS.map((option, index) => {
                    const active = value.identity_anchor_mode === option.value
                    return (
                      <button
                        key={option.value}
                        ref={(el) => {
                          anchorRefs.current[option.value] = el
                        }}
                        type="button"
                        aria-pressed={active}
                        tabIndex={active || (activeAnchorIndex < 0 && index === 0) ? 0 : -1}
                        disabled={disabled}
                        className="nrm-restoration-radio"
                        onClick={() => patch({ identity_anchor_mode: option.value })}
                        onKeyDown={handleAnchorKeyDown}
                      >
                        {option.label}
                      </button>
                    )
                  })}
                </div>
                <p id={ids.anchorHint} className="nrm-restoration-hint">
                  {activeAnchor.hint}
                </p>
              </div>

              {value.identity_anchor_mode === 'custom_reference' && (
                <div className="nrm-restoration-ref-picker">
                  <div className="nrm-restoration-ref-thumb-frame">
                    {hasPreviewUrl ? (
                      <img
                        src={value.reference_face_preview_url!}
                        alt="Selected reference face preview"
                        width={44}
                        height={44}
                        className="nrm-restoration-ref-thumb-img"
                      />
                    ) : (
                      <PortraitPlaceholderIcon />
                    )}
                  </div>
                  <div className="nrm-restoration-ref-meta">
                    <span
                      className="nrm-restoration-ref-name"
                      title={value.reference_face_path ?? undefined}
                    >
                      {refFileName ?? 'No photo selected'}
                    </span>
                    <div className="nrm-restoration-ref-actions">
                      <button
                        type="button"
                        className="nrm-restoration-action-btn"
                        disabled={disabled}
                        onClick={() => onPickReferenceFace?.()}
                      >
                        {hasRefPath ? 'Replace' : 'Browse Photo'}
                      </button>
                      {(hasRefPath || hasPreviewUrl) && (
                        <button
                          type="button"
                          className="nrm-restoration-action-btn nrm-restoration-action-quiet"
                          disabled={disabled}
                          onClick={handleRemovePhoto}
                        >
                          Remove
                        </button>
                      )}
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </fieldset>

      {blockers.length > 0 && (
        <div
          role="alert"
          className={
            noSpecialistActive
              ? 'nrm-restoration-banner nrm-restoration-banner-danger'
              : 'nrm-restoration-banner nrm-restoration-banner-warning'
          }
        >
          <div className="nrm-restoration-banner-head">
            <AlertIcon />
            <span className="nrm-restoration-banner-title">
              {noSpecialistActive ? 'No specialist active' : 'Action required before running'}
            </span>
          </div>
          <ul className="nrm-restoration-banner-list">
            {blockers.map((blocker) => (
              <li key={blocker.code}>{blocker.message}</li>
            ))}
          </ul>
          {noSpecialistActive && (
            <button
              type="button"
              className="nrm-restoration-recovery-btn"
              disabled={disabled}
              onClick={() => patch({ restore_general_enabled: true })}
            >
              Enable General Mosaic
            </button>
          )}
        </div>
      )}
    </div>
  )
}
