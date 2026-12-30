import {
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
} from 'react'

export const PREFERENCES_STORAGE_KEY = 'nirmal.studio-preferences.v1'

export const STUDIO_THEMES = ['mineral', 'slate', 'paper', 'high-contrast'] as const
export type StudioTheme = (typeof STUDIO_THEMES)[number]

export const UI_DENSITIES = ['comfortable', 'compact'] as const
export type UiDensity = (typeof UI_DENSITIES)[number]

export const ANIMATION_INTENSITIES = ['system', 'full', 'reduced', 'off'] as const
export type AnimationIntensity = (typeof ANIMATION_INTENSITIES)[number]

export type EffectiveMotion = 'full' | 'reduced' | 'off'

export const FONT_SCALE_MIN = 0.85
export const FONT_SCALE_MAX = 1.35
export const FONT_SCALE_STEP = 0.05
export const FONT_SCALE_DEFAULT = 1

export interface StudioPreferences {
  theme: StudioTheme
  fontScale: number
  density: UiDensity
  liteMode: boolean
  animation: AnimationIntensity
}

export const DEFAULT_STUDIO_PREFERENCES: StudioPreferences = Object.freeze({
  theme: 'mineral',
  fontScale: FONT_SCALE_DEFAULT,
  density: 'comfortable',
  liteMode: false,
  animation: 'system',
})

export interface StorageLike {
  getItem(key: string): string | null
  setItem(key: string, value: string): void
}

export interface MatchMediaHost {
  matchMedia?: (query: string) => {
    matches: boolean
    addEventListener?: (type: 'change', listener: (event: MediaQueryListEvent) => void) => void
    removeEventListener?: (type: 'change', listener: (event: MediaQueryListEvent) => void) => void
  }
}

export interface RootStyleTarget {
  setAttribute(name: string, value: string): void
  style: {
    setProperty(name: string, value: string): void
    colorScheme?: string
  }
}

export interface PreferenceRootState {
  attributes: Record<string, string>
  cssVariables: Record<string, string>
  effectiveMotion: EffectiveMotion
  colorScheme: 'dark' | 'light'
}

const THEME_OPTIONS: ReadonlyArray<{
  value: StudioTheme
  label: string
  description: string
}> = [
  {
    value: 'mineral',
    label: 'Mineral',
    description: 'Obsidian charcoal reference monitor palette.',
  },
  {
    value: 'slate',
    label: 'Slate',
    description: 'Low-glare cool slate dark palette.',
  },
  {
    value: 'paper',
    label: 'Paper',
    description: 'Bright daylight palette with neutral dark preview matte.',
  },
  {
    value: 'high-contrast',
    label: 'High contrast',
    description: 'Solid borders, maximum contrast, crisp focus rings.',
  },
]

const DENSITY_OPTIONS: ReadonlyArray<{
  value: UiDensity
  label: string
  description: string
}> = [
  {
    value: 'comfortable',
    label: 'Comfortable',
    description: 'Standard Studio spacing.',
  },
  {
    value: 'compact',
    label: 'Compact',
    description: 'Tighter vertical padding for dense queues.',
  },
]

const ANIMATION_OPTIONS: ReadonlyArray<{
  value: AnimationIntensity
  label: string
  description: string
}> = [
  {
    value: 'system',
    label: 'Follow OS',
    description: 'Uses your operating system motion preference.',
  },
  {
    value: 'full',
    label: 'Full',
    description: 'Standard transitions unless OS reduced motion is active.',
  },
  {
    value: 'reduced',
    label: 'Reduced',
    description: 'Removes ambient sweeps, shimmer, and hover tilt.',
  },
  {
    value: 'off',
    label: 'Off',
    description: 'Disables CSS animations and transitions immediately.',
  },
]

const REDUCED_MOTION_QUERY = '(prefers-reduced-motion: reduce)'
const FOCUSABLE_SELECTOR = [
  'button:not([disabled])',
  'input:not([disabled])',
  'select:not([disabled])',
  'textarea:not([disabled])',
  'a[href]',
  '[tabindex]:not([tabindex="-1"])',
].join(', ')

function isStudioTheme(value: unknown): value is StudioTheme {
  return typeof value === 'string' && (STUDIO_THEMES as readonly string[]).includes(value)
}

function isUiDensity(value: unknown): value is UiDensity {
  return typeof value === 'string' && (UI_DENSITIES as readonly string[]).includes(value)
}

function isAnimationIntensity(value: unknown): value is AnimationIntensity {
  return typeof value === 'string' && (ANIMATION_INTENSITIES as readonly string[]).includes(value)
}

export function clampFontScale(value: number): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    return FONT_SCALE_DEFAULT
  }
  const clamped = Math.min(FONT_SCALE_MAX, Math.max(FONT_SCALE_MIN, value))
  return Math.round(clamped * 100) / 100
}

export function sanitizeStudioPreferences(raw: unknown): StudioPreferences {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return { ...DEFAULT_STUDIO_PREFERENCES }
  }
  const record = raw as Record<string, unknown>
  return {
    theme: isStudioTheme(record.theme) ? record.theme : DEFAULT_STUDIO_PREFERENCES.theme,
    fontScale: clampFontScale(
      typeof record.fontScale === 'number' ? record.fontScale : DEFAULT_STUDIO_PREFERENCES.fontScale,
    ),
    density: isUiDensity(record.density) ? record.density : DEFAULT_STUDIO_PREFERENCES.density,
    liteMode: typeof record.liteMode === 'boolean' ? record.liteMode : DEFAULT_STUDIO_PREFERENCES.liteMode,
    animation: isAnimationIntensity(record.animation)
      ? record.animation
      : DEFAULT_STUDIO_PREFERENCES.animation,
  }
}

function getDefaultStorage(): StorageLike | null {
  try {
    if (typeof window === 'undefined' || !window.localStorage) {
      return null
    }
    return window.localStorage
  } catch {
    return null
  }
}

export function loadStudioPreferences(storage: StorageLike | null = getDefaultStorage()): StudioPreferences {
  if (!storage) {
    return { ...DEFAULT_STUDIO_PREFERENCES }
  }
  try {
    const raw = storage.getItem(PREFERENCES_STORAGE_KEY)
    if (!raw) {
      return { ...DEFAULT_STUDIO_PREFERENCES }
    }
    return sanitizeStudioPreferences(JSON.parse(raw))
  } catch {
    return { ...DEFAULT_STUDIO_PREFERENCES }
  }
}

export function saveStudioPreferences(
  preferences: StudioPreferences,
  storage: StorageLike | null = getDefaultStorage(),
): boolean {
  if (!storage) {
    return false
  }
  const sanitized = sanitizeStudioPreferences(preferences)
  try {
    storage.setItem(PREFERENCES_STORAGE_KEY, JSON.stringify(sanitized))
    return true
  } catch {
    return false
  }
}

export function resolveEffectiveMotion(
  animation: AnimationIntensity,
  osPrefersReducedMotion: boolean,
): EffectiveMotion {
  if (animation === 'off') {
    return 'off'
  }
  if (osPrefersReducedMotion) {
    return 'reduced'
  }
  if (animation === 'reduced') {
    return 'reduced'
  }
  return 'full'
}

export function readOsPrefersReducedMotion(
  target: MatchMediaHost | null = typeof window !== 'undefined' ? window : null,
): boolean {
  try {
    if (!target || typeof target.matchMedia !== 'function') {
      return false
    }
    return Boolean(target.matchMedia(REDUCED_MOTION_QUERY).matches)
  } catch {
    return false
  }
}

export function getPreferenceRootState(
  preferences: StudioPreferences,
  osPrefersReducedMotion: boolean,
): PreferenceRootState {
  const safe = sanitizeStudioPreferences(preferences)
  const effectiveMotion = resolveEffectiveMotion(safe.animation, osPrefersReducedMotion)
  const colorScheme: 'dark' | 'light' = safe.theme === 'paper' ? 'light' : 'dark'
  const baseFontSize = Math.round(16 * safe.fontScale * 100) / 100
  return {
    attributes: {
      'data-nirmal-theme': safe.theme,
      'data-nirmal-density': safe.density,
      'data-nirmal-lite': safe.liteMode ? 'on' : 'off',
      'data-nirmal-motion': effectiveMotion,
      'data-nirmal-motion-pref': safe.animation,
      'data-nirmal-font-scaled': safe.fontScale !== FONT_SCALE_DEFAULT ? 'true' : 'false',
    },
    cssVariables: {
      '--nirmal-font-scale': String(safe.fontScale),
      '--nirmal-base-font-size': `${baseFontSize}px`,
      '--nirmal-density-scale': safe.density === 'compact' ? '0.82' : '1',
    },
    effectiveMotion,
    colorScheme,
  }
}

export function applyStudioPreferencesToRoot(
  preferences: StudioPreferences,
  root: RootStyleTarget | null = typeof document !== 'undefined' ? document.documentElement : null,
  osPrefersReducedMotion: boolean = readOsPrefersReducedMotion(),
): EffectiveMotion {
  const state = getPreferenceRootState(preferences, osPrefersReducedMotion)
  if (!root) {
    return state.effectiveMotion
  }
  for (const [name, value] of Object.entries(state.attributes)) {
    root.setAttribute(name, value)
  }
  for (const [name, value] of Object.entries(state.cssVariables)) {
    root.style.setProperty(name, value)
  }
  root.style.colorScheme = state.colorScheme
  return state.effectiveMotion
}

export function bootstrapStudioPreferences(): StudioPreferences {
  const preferences = loadStudioPreferences()
  applyStudioPreferencesToRoot(preferences)
  return preferences
}

export function formatFontScalePercent(fontScale: number): string {
  return `${Math.round(clampFontScale(fontScale) * 100)}%`
}

function describeEffectiveMotion(
  animation: AnimationIntensity,
  osPrefersReducedMotion: boolean,
  effectiveMotion: EffectiveMotion,
): string {
  if (animation === 'off') {
    return 'CSS animations and transitions are off.'
  }
  if (osPrefersReducedMotion && animation === 'full') {
    return 'OS reduced motion is active and overrides Full motion (effective: reduced).'
  }
  if (osPrefersReducedMotion && animation === 'system') {
    return 'OS reduced motion is active and honored automatically (effective: reduced).'
  }
  if (effectiveMotion === 'reduced') {
    return 'Reduced motion is active: ambient sweeps and hover tilts are disabled.'
  }
  return 'Full interface motion is active (OS reduced motion is off).'
}

export interface StudioPreferencesPanelProps {
  /** Opens the panel on initial render; primarily useful for SSR inspection and tests. */
  defaultOpen?: boolean
}

export function StudioPreferencesPanel({ defaultOpen = false }: StudioPreferencesPanelProps) {
  const [open, setOpen] = useState(defaultOpen)
  const [preferences, setPreferences] = useState<StudioPreferences>(() => loadStudioPreferences())
  const [osPrefersReducedMotion, setOsPrefersReducedMotion] = useState<boolean>(() =>
    readOsPrefersReducedMotion(),
  )
  const [statusNote, setStatusNote] = useState('')

  const triggerRef = useRef<HTMLButtonElement | null>(null)
  const dialogRef = useRef<HTMLDivElement | null>(null)
  const closeButtonRef = useRef<HTMLButtonElement | null>(null)
  const wasOpenRef = useRef(defaultOpen)

  const baseId = useId()
  const panelId = `${baseId}-panel`
  const titleId = `${baseId}-title`
  const descId = `${baseId}-desc`
  const scaleInputId = `${baseId}-font-scale`

  const effectiveMotion = useMemo(
    () => resolveEffectiveMotion(preferences.animation, osPrefersReducedMotion),
    [preferences.animation, osPrefersReducedMotion],
  )

  useEffect(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
      return
    }
    const query = window.matchMedia(REDUCED_MOTION_QUERY)
    setOsPrefersReducedMotion(query.matches)
    const onChange = (event: MediaQueryListEvent) => {
      setOsPrefersReducedMotion(event.matches)
    }
    query.addEventListener('change', onChange)
    return () => {
      query.removeEventListener('change', onChange)
    }
  }, [])

  useEffect(() => {
    const effective = applyStudioPreferencesToRoot(preferences, document.documentElement, osPrefersReducedMotion)
    if (typeof window !== 'undefined' && typeof window.dispatchEvent === 'function') {
      window.dispatchEvent(
        new CustomEvent('nirmal:preferences-change', {
          detail: { preferences, effectiveMotion: effective },
        }),
      )
    }
  }, [preferences, osPrefersReducedMotion])

  useEffect(() => {
    if (typeof window === 'undefined') return
    const onExternalLiteToggle = (event: Event) => {
      const detail = (event as CustomEvent<{ liteMode?: boolean }>).detail
      if (typeof detail?.liteMode !== 'boolean') return
      setPreferences((current) => {
        if (current.liteMode === detail.liteMode) return current
        const next = sanitizeStudioPreferences({ ...current, liteMode: detail.liteMode })
        saveStudioPreferences(next)
        return next
      })
    }
    const onExternalThemeToggle = (event: Event) => {
      const detail = (event as CustomEvent<{ theme?: StudioTheme }>).detail
      if (!isStudioTheme(detail?.theme)) return
      setPreferences((current) => {
        if (current.theme === detail.theme) return current
        const next = sanitizeStudioPreferences({ ...current, theme: detail.theme })
        saveStudioPreferences(next)
        return next
      })
    }
    window.addEventListener('nirmal:set-lite-mode', onExternalLiteToggle)
    window.addEventListener('nirmal:set-theme', onExternalThemeToggle)
    return () => {
      window.removeEventListener('nirmal:set-lite-mode', onExternalLiteToggle)
      window.removeEventListener('nirmal:set-theme', onExternalThemeToggle)
    }
  }, [])

  useEffect(() => {
    if (open && !wasOpenRef.current) {
      closeButtonRef.current?.focus()
    } else if (!open && wasOpenRef.current) {
      triggerRef.current?.focus()
    }
    wasOpenRef.current = open
  }, [open])

  const updatePreferences = useCallback(
    (
      updater: (current: StudioPreferences) => StudioPreferences,
      message?: string | ((next: StudioPreferences) => string),
    ) => {
      const next = sanitizeStudioPreferences(updater(preferences))
      setPreferences(next)
      const saved = saveStudioPreferences(next)
      if (!saved) {
        setStatusNote('Applied for this session. Local storage is unavailable; preference was not persisted.')
      } else {
        setStatusNote(typeof message === 'function' ? message(next) : (message ?? 'Saved locally.'))
      }
    },
    [preferences],
  )

  const closePanel = useCallback(() => {
    setOpen(false)
  }, [])

  const handleDialogKeyDown = useCallback(
    (event: ReactKeyboardEvent<HTMLDivElement>) => {
      if (event.key === 'Escape') {
        event.preventDefault()
        event.stopPropagation()
        closePanel()
        return
      }
      if (event.key !== 'Tab') {
        return
      }
      const container = dialogRef.current
      if (!container) {
        return
      }
      const focusables = Array.from(container.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR))
      if (focusables.length === 0) {
        return
      }
      const first = focusables[0]
      const last = focusables[focusables.length - 1]
      const active = document.activeElement
      if (event.shiftKey) {
        if (active === first || !container.contains(active)) {
          event.preventDefault()
          last.focus()
        }
      } else if (active === last || !container.contains(active)) {
        event.preventDefault()
        first.focus()
      }
    },
    [closePanel],
  )

  const handleReset = useCallback(() => {
    updatePreferences(
      () => ({ ...DEFAULT_STUDIO_PREFERENCES }),
      'Display and accessibility preferences reset to defaults.',
    )
  }, [updatePreferences])

  const scalePercent = formatFontScalePercent(preferences.fontScale)
  const canDecreaseFont = preferences.fontScale > FONT_SCALE_MIN
  const canIncreaseFont = preferences.fontScale < FONT_SCALE_MAX
  const motionSummary = describeEffectiveMotion(
    preferences.animation,
    osPrefersReducedMotion,
    effectiveMotion,
  )

  return (
    <div className="nirmal-prefs-root">
      <button
        ref={triggerRef}
        type="button"
        className="nirmal-prefs-trigger"
        aria-label="Display and accessibility preferences"
        aria-expanded={open}
        aria-controls={panelId}
        aria-haspopup="dialog"
        onClick={() => setOpen((current) => !current)}
      >
        <svg className="nirmal-prefs-trigger-icon" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false">
          <path d="M4 7h5m4 0h7M4 17h9m4 0h3" />
          <circle cx="11" cy="7" r="2" />
          <circle cx="15" cy="17" r="2" />
        </svg>
        <span>Display</span>
      </button>

      {open && (
        <div
          className="nirmal-prefs-backdrop"
          role="presentation"
          onClick={(event) => {
            if (event.target === event.currentTarget) {
              closePanel()
            }
          }}
        >
          <div
            ref={dialogRef}
            id={panelId}
            className="nirmal-prefs-dialog"
            role="dialog"
            aria-modal="true"
            aria-labelledby={titleId}
            aria-describedby={descId}
            onKeyDown={handleDialogKeyDown}
          >
            <header className="nirmal-prefs-header">
              <div>
                <p className="nirmal-prefs-eyebrow">Local UI preferences</p>
                <h2 id={titleId}>Display &amp; accessibility</h2>
              </div>
              <button
                ref={closeButtonRef}
                type="button"
                className="nirmal-prefs-icon-button"
                aria-label="Close display and accessibility preferences"
                onClick={closePanel}
              >
                Close
              </button>
            </header>

            <p id={descId} className="nirmal-prefs-disclaimer">
              These controls change local interface appearance only and are stored in this browser.
              They do not configure video processing or indicate backend worker readiness.
            </p>

            <div className="nirmal-prefs-body">
              <fieldset className="nirmal-prefs-fieldset">
                <legend>Theme</legend>
                <div className="nirmal-prefs-option-grid">
                  {THEME_OPTIONS.map((option) => (
                    <label
                      key={option.value}
                      className={`nirmal-prefs-option${preferences.theme === option.value ? ' nirmal-prefs-option-active' : ''}`}
                    >
                      <input
                        type="radio"
                        name={`${baseId}-theme`}
                        value={option.value}
                        checked={preferences.theme === option.value}
                        onChange={() =>
                          updatePreferences(
                            (current) => ({ ...current, theme: option.value }),
                            `Theme set to ${option.label}.`,
                          )
                        }
                      />
                      <span className="nirmal-prefs-option-text">
                        <strong>{option.label}</strong>
                        <small>{option.description}</small>
                      </span>
                    </label>
                  ))}
                </div>
              </fieldset>

              <fieldset className="nirmal-prefs-fieldset">
                <legend>Adaptive text scale</legend>
                <div className="nirmal-prefs-scale-header">
                  <label htmlFor={scaleInputId}>
                    Interface size ({formatFontScalePercent(FONT_SCALE_MIN)}–{formatFontScalePercent(FONT_SCALE_MAX)})
                  </label>
                  <output htmlFor={scaleInputId} className="nirmal-prefs-scale-value">
                    {scalePercent}
                  </output>
                </div>
                <div className="nirmal-prefs-scale-controls">
                  <button
                    type="button"
                    className="nirmal-prefs-step-button"
                    aria-label="Decrease text scale"
                    disabled={!canDecreaseFont}
                    onClick={() =>
                      updatePreferences(
                        (current) => ({
                          ...current,
                          fontScale: clampFontScale(current.fontScale - FONT_SCALE_STEP),
                        }),
                        (next) => `Text scale set to ${formatFontScalePercent(next.fontScale)}.`,
                      )
                    }
                  >
                    <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" aria-hidden="true" focusable="false">
                      <path d="M5 12h14" />
                    </svg>
                  </button>
                  <input
                    id={scaleInputId}
                    className="nirmal-prefs-range"
                    type="range"
                    min={FONT_SCALE_MIN}
                    max={FONT_SCALE_MAX}
                    step={FONT_SCALE_STEP}
                    value={preferences.fontScale}
                    aria-valuetext={scalePercent}
                    onChange={(event) => {
                      const nextScale = clampFontScale(Number(event.currentTarget.value))
                      updatePreferences(
                        (current) => ({ ...current, fontScale: nextScale }),
                        (next) => `Text scale set to ${formatFontScalePercent(next.fontScale)}.`,
                      )
                    }}
                  />
                  <button
                    type="button"
                    className="nirmal-prefs-step-button"
                    aria-label="Increase text scale"
                    disabled={!canIncreaseFont}
                    onClick={() =>
                      updatePreferences(
                        (current) => ({
                          ...current,
                          fontScale: clampFontScale(current.fontScale + FONT_SCALE_STEP),
                        }),
                        (next) => `Text scale set to ${formatFontScalePercent(next.fontScale)}.`,
                      )
                    }
                  >
                    <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" aria-hidden="true" focusable="false">
                      <path d="M5 12h14M12 5v14" />
                    </svg>
                  </button>
                </div>
                {preferences.fontScale !== FONT_SCALE_DEFAULT && (
                  <button
                    type="button"
                    className="nirmal-prefs-inline-reset"
                    onClick={() =>
                      updatePreferences(
                        (current) => ({ ...current, fontScale: FONT_SCALE_DEFAULT }),
                        'Text scale reset to 100%.',
                      )
                    }
                  >
                    Reset text scale to 100%
                  </button>
                )}
              </fieldset>

              <fieldset className="nirmal-prefs-fieldset">
                <legend>UI density</legend>
                <div className="nirmal-prefs-option-row">
                  {DENSITY_OPTIONS.map((option) => (
                    <label
                      key={option.value}
                      className={`nirmal-prefs-option${preferences.density === option.value ? ' nirmal-prefs-option-active' : ''}`}
                    >
                      <input
                        type="radio"
                        name={`${baseId}-density`}
                        value={option.value}
                        checked={preferences.density === option.value}
                        onChange={() =>
                          updatePreferences(
                            (current) => ({ ...current, density: option.value }),
                            `UI density set to ${option.label}.`,
                          )
                        }
                      />
                      <span className="nirmal-prefs-option-text">
                        <strong>{option.label}</strong>
                        <small>{option.description}</small>
                      </span>
                    </label>
                  ))}
                </div>
                <label className="nirmal-prefs-toggle">
                  <input
                    type="checkbox"
                    checked={preferences.liteMode}
                    onChange={(event) => {
                      const nextLite = event.currentTarget.checked
                      updatePreferences(
                        (current) => ({ ...current, liteMode: nextLite }),
                        nextLite ? 'Lite mode enabled.' : 'Lite mode disabled.',
                      )
                    }}
                  />
                  <span className="nirmal-prefs-option-text">
                    <strong>Lite mode</strong>
                    <small>Reduces decorative grid overlays, glass sheen, shadows, and 3D depth.</small>
                  </span>
                </label>
              </fieldset>

              <fieldset className="nirmal-prefs-fieldset">
                <legend>Animation &amp; motion</legend>
                <div className="nirmal-prefs-option-grid">
                  {ANIMATION_OPTIONS.map((option) => (
                    <label
                      key={option.value}
                      className={`nirmal-prefs-option${preferences.animation === option.value ? ' nirmal-prefs-option-active' : ''}`}
                    >
                      <input
                        type="radio"
                        name={`${baseId}-motion`}
                        value={option.value}
                        checked={preferences.animation === option.value}
                        onChange={() =>
                          updatePreferences(
                            (current) => ({ ...current, animation: option.value }),
                            `Motion preference set to ${option.label}.`,
                          )
                        }
                      />
                      <span className="nirmal-prefs-option-text">
                        <strong>{option.label}</strong>
                        <small>{option.description}</small>
                      </span>
                    </label>
                  ))}
                </div>
                <p className="nirmal-prefs-motion-note" role="status">
                  {motionSummary}
                </p>
              </fieldset>
            </div>

            <footer className="nirmal-prefs-footer">
              <p className="nirmal-prefs-status" role="status" aria-live="polite">
                {statusNote}
              </p>
              <div className="nirmal-prefs-footer-actions">
                <button
                  type="button"
                  className="nirmal-prefs-secondary-button"
                  onClick={handleReset}
                >
                  Reset defaults
                </button>
                <button
                  type="button"
                  className="nirmal-prefs-primary-button"
                  onClick={closePanel}
                >
                  Done
                </button>
              </div>
            </footer>
          </div>
        </div>
      )}
    </div>
  )
}
