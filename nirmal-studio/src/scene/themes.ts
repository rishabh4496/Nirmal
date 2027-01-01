export type OpticalThemeId =
  | 'reference-obsidian'
  | 'prism-caustics'
  | 'anamorphic-bokeh'
  | 'pixel-dissolve-lattice'
  | 'frosted-silica'

export type WorkflowMode = 'demosaic' | 'deblur' | 'upscale' | 'convert_subtitles'

export interface OpticalThemeMeta {
  readonly id: OpticalThemeId
  readonly label: string
  readonly description: string
  readonly colorScheme: 'dark' | 'light'
  readonly animated: boolean
  readonly surfaceBg: string
  readonly surfaceAlt: string
  readonly rimColor: string
  readonly vignetteStrength: number
  readonly spectralIntensity: number
  readonly chromaCast: number
  readonly palette: readonly string[]
}

export interface WorkflowModeAccent {
  readonly mode: WorkflowMode
  readonly label: string
  readonly hex: string
  readonly rgb: readonly [number, number, number]
  readonly softRgba: string
  readonly glowRgba: string
}

export const DEFAULT_OPTICAL_THEME: OpticalThemeId = 'reference-obsidian'

export const OPTICAL_THEME_IDS: readonly OpticalThemeId[] = [
  'reference-obsidian',
  'prism-caustics',
  'anamorphic-bokeh',
  'pixel-dissolve-lattice',
  'frosted-silica',
] as const

export const OPTICAL_THEMES: readonly OpticalThemeMeta[] = [
  {
    id: 'reference-obsidian',
    label: 'Reference Obsidian',
    description:
      'Neutral #090A0D reference grading darkroom with zero chroma cast and ultra-subtle vignette.',
    colorScheme: 'dark',
    animated: false,
    surfaceBg: '#090A0D',
    surfaceAlt: '#0D0F14',
    rimColor: 'rgba(255, 255, 255, 0.08)',
    vignetteStrength: 0.28,
    spectralIntensity: 0,
    chromaCast: 0,
    palette: ['#090A0D', '#0D0F14', '#161A22'],
  },
  {
    id: 'prism-caustics',
    label: 'Prism Caustics',
    description:
      'Subtle dark-glass dispersion caustics refracting spectral cyan, violet, amber, and emerald bands.',
    colorScheme: 'dark',
    animated: true,
    surfaceBg: '#090A0D',
    surfaceAlt: '#0E121B',
    rimColor: 'rgba(220, 236, 255, 0.14)',
    vignetteStrength: 0.42,
    spectralIntensity: 0.22,
    chromaCast: 0.24,
    palette: ['#22D3EE', '#A78BFA', '#F59E0B', '#10B981'],
  },
  {
    id: 'anamorphic-bokeh',
    label: 'Anamorphic Bokeh',
    description:
      'Elliptical cinema lens flares and soft depth-of-field bokeh discs drifting smoothly across dark glass.',
    colorScheme: 'dark',
    animated: true,
    surfaceBg: '#090A0D',
    surfaceAlt: '#0F131C',
    rimColor: 'rgba(210, 228, 255, 0.12)',
    vignetteStrength: 0.46,
    spectralIntensity: 0.26,
    chromaCast: 0.2,
    palette: ['#22D3EE', '#A78BFA', '#F59E0B', '#10B981'],
  },
  {
    id: 'pixel-dissolve-lattice',
    label: 'Pixel-Dissolve Lattice',
    description:
      'Fine mosaic grid cells dissolving smoothly into crisp optical geometry around the viewport center.',
    colorScheme: 'dark',
    animated: true,
    surfaceBg: '#090A0D',
    surfaceAlt: '#10141C',
    rimColor: 'rgba(180, 220, 255, 0.11)',
    vignetteStrength: 0.38,
    spectralIntensity: 0.18,
    chromaCast: 0.16,
    palette: ['#22D3EE', '#A78BFA', '#334155', '#1E293B'],
  },
  {
    id: 'frosted-silica',
    label: 'Frosted Silica',
    description:
      'Clean daylight frosted-glass silica surface (#F3F5F8 / #E7ECF2) with subtle prism refraction.',
    colorScheme: 'light',
    animated: true,
    surfaceBg: '#F3F5F8',
    surfaceAlt: '#E7ECF2',
    rimColor: 'rgba(255, 255, 255, 0.72)',
    vignetteStrength: 0.08,
    spectralIntensity: 0.16,
    chromaCast: 0.12,
    palette: ['#F3F5F8', '#E7ECF2', '#22D3EE', '#A78BFA', '#F59E0B', '#10B981'],
  },
] as const

export const OPTICAL_THEME_MAP: Readonly<Record<OpticalThemeId, OpticalThemeMeta>> = Object.freeze(
  OPTICAL_THEMES.reduce(
    (acc, theme) => {
      acc[theme.id] = theme
      return acc
    },
    {} as Record<OpticalThemeId, OpticalThemeMeta>,
  ),
)

export const WORKFLOW_MODE_ACCENTS: Readonly<Record<WorkflowMode, WorkflowModeAccent>> =
  Object.freeze({
    demosaic: {
      mode: 'demosaic',
      label: 'De-Mosaic',
      hex: '#22D3EE',
      rgb: [34, 211, 238],
      softRgba: 'rgba(34, 211, 238, 0.16)',
      glowRgba: 'rgba(34, 211, 238, 0.38)',
    },
    deblur: {
      mode: 'deblur',
      label: 'Deblur',
      hex: '#F59E0B',
      rgb: [245, 158, 11],
      softRgba: 'rgba(245, 158, 11, 0.16)',
      glowRgba: 'rgba(245, 158, 11, 0.38)',
    },
    upscale: {
      mode: 'upscale',
      label: 'Upscale',
      hex: '#A78BFA',
      rgb: [167, 139, 250],
      softRgba: 'rgba(167, 139, 250, 0.16)',
      glowRgba: 'rgba(167, 139, 250, 0.38)',
    },
    convert_subtitles: {
      mode: 'convert_subtitles',
      label: 'Convert & Subtitles',
      hex: '#10B981',
      rgb: [16, 185, 129],
      softRgba: 'rgba(16, 185, 129, 0.16)',
      glowRgba: 'rgba(16, 185, 129, 0.38)',
    },
  })

export function isOpticalThemeId(value: string | null | undefined): value is OpticalThemeId {
  return value != null && Object.prototype.hasOwnProperty.call(OPTICAL_THEME_MAP, value)
}

export function getOpticalTheme(id?: string | null): OpticalThemeMeta {
  if (isOpticalThemeId(id)) {
    return OPTICAL_THEME_MAP[id]
  }
  return OPTICAL_THEME_MAP[DEFAULT_OPTICAL_THEME]
}

export function getWorkflowModeAccent(mode?: string | null): WorkflowModeAccent {
  if (mode != null && Object.prototype.hasOwnProperty.call(WORKFLOW_MODE_ACCENTS, mode)) {
    return WORKFLOW_MODE_ACCENTS[mode as WorkflowMode]
  }
  return WORKFLOW_MODE_ACCENTS.demosaic
}

export interface OpticalScenePauseInput {
  isInferring?: boolean
  paused?: boolean
  documentHidden?: boolean
  prefersReducedMotion?: boolean
  theme?: OpticalThemeId
}

/** Pure helper determining when the ambient backdrop must cancel RAF (0% CPU/GPU). */
export function shouldPauseOpticalScene({
  isInferring = false,
  paused = false,
  documentHidden = false,
  prefersReducedMotion = false,
  theme = DEFAULT_OPTICAL_THEME,
}: OpticalScenePauseInput): boolean {
  if (isInferring || paused || documentHidden || prefersReducedMotion) return true
  return !getOpticalTheme(theme).animated
}
