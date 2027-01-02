import { createTransientStore, useTransientSelector, type EqualityFn } from '../stores/stageStore.ts'
import type { OpticalThemeId } from './themes.ts'

export type SceneEffectId = 'crystals' | 'ribbons' | 'tunnel' | 'cubes' | 'helix' | 'galaxy'

export interface SceneEffectMeta {
  readonly id: SceneEffectId
  readonly name: string
  readonly mood: string
  readonly badge: string
}

export const SCENE_EFFECTS: readonly SceneEffectMeta[] = [
  { id: 'crystals', name: 'Prism Crystals', mood: 'Faceted bipyramid gems orbiting in 3D space', badge: '3D Facets' },
  { id: 'ribbons', name: 'Spectral Aurora', mood: 'Layered silk curtains folding in deep perspective', badge: '3D Shader' },
  { id: 'tunnel', name: 'Optical Tunnel', mood: 'Beveled hexagonal light rings steering with pointer', badge: '3D Depth' },
  { id: 'cubes', name: 'Mosaic Plaza', mood: 'Isometric breathing voxel city with glowing trims', badge: 'Instanced' },
  { id: 'helix', name: 'Temporal Helix', mood: 'Counter-rotating spatio-temporal frame strands', badge: '3D Points' },
  { id: 'galaxy', name: 'Aperture Nebula', mood: 'Spiraling chromatic starfield with lens parallax', badge: '3D Field' },
] as const

export const THEME_DEFAULT_EFFECT: Readonly<Record<OpticalThemeId, SceneEffectId>> = {
  'reference-obsidian': 'crystals',
  'prism-caustics': 'ribbons',
  'anamorphic-bokeh': 'galaxy',
  'pixel-dissolve-lattice': 'cubes',
  'frosted-silica': 'crystals',
}

export interface LayoutPresetMeta {
  readonly id: string
  readonly name: string
  readonly hint: string
  readonly leftOpen: boolean
  readonly rightOpen: boolean
  readonly timelineOpen: boolean
  readonly leftWidth: number
  readonly rightWidth: number
}

export const STUDIO_LAYOUT_PRESETS: readonly LayoutPresetMeta[] = [
  { id: 'balanced', name: 'Balanced', hint: 'Media bin, stage, inspector & timeline', leftOpen: true, rightOpen: true, timelineOpen: true, leftWidth: 264, rightWidth: 364 },
  { id: 'focus', name: 'Big Preview', hint: 'Full-bleed stage & timeline only', leftOpen: false, rightOpen: false, timelineOpen: true, leftWidth: 256, rightWidth: 364 },
  { id: 'cinema', name: 'Pure Stage', hint: 'Unobstructed 1:1 grading canvas', leftOpen: false, rightOpen: false, timelineOpen: false, leftWidth: 256, rightWidth: 364 },
  { id: 'tuning', name: 'Fine Tuning', hint: 'Wide specialist deck & compact bin', leftOpen: true, rightOpen: true, timelineOpen: true, leftWidth: 220, rightWidth: 448 },
] as const

export interface ScenePrefsState {
  effect: SceneEffectId
  effectPinnedByUser: boolean
  speed: number
  strength: number
  liteMode: boolean
  rightDeckOpen: boolean
  timelineOpen: boolean
}

const STORAGE_KEY = 'nirmal.scene-prefs.v1'

export const INITIAL_SCENE_PREFS: ScenePrefsState = {
  effect: 'crystals',
  effectPinnedByUser: false,
  speed: 1,
  strength: 1,
  liteMode: false,
  rightDeckOpen: true,
  timelineOpen: true,
}

function isEffectId(v: unknown): v is SceneEffectId {
  return typeof v === 'string' && SCENE_EFFECTS.some((e) => e.id === v)
}

function loadScenePrefs(): ScenePrefsState {
  try {
    if (typeof window === 'undefined' || !window.localStorage) return { ...INITIAL_SCENE_PREFS }
    const raw = window.localStorage.getItem(STORAGE_KEY)
    if (!raw) return { ...INITIAL_SCENE_PREFS }
    const parsed = JSON.parse(raw) as Partial<ScenePrefsState>
    return {
      effect: isEffectId(parsed.effect) ? parsed.effect : INITIAL_SCENE_PREFS.effect,
      effectPinnedByUser: Boolean(parsed.effectPinnedByUser),
      speed: typeof parsed.speed === 'number' && Number.isFinite(parsed.speed)
        ? Math.min(2, Math.max(0.25, parsed.speed))
        : 1,
      strength: typeof parsed.strength === 'number' && Number.isFinite(parsed.strength)
        ? Math.min(2, Math.max(0.25, parsed.strength))
        : 1,
      liteMode: typeof parsed.liteMode === 'boolean' ? parsed.liteMode : false,
      rightDeckOpen: typeof parsed.rightDeckOpen === 'boolean' ? parsed.rightDeckOpen : true,
      timelineOpen: typeof parsed.timelineOpen === 'boolean' ? parsed.timelineOpen : true,
    }
  } catch {
    return { ...INITIAL_SCENE_PREFS }
  }
}

export const scenePrefsStore = createTransientStore<ScenePrefsState>(loadScenePrefs())

function saveScenePrefs(): void {
  try {
    if (typeof window === 'undefined' || !window.localStorage) return
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(scenePrefsStore.getState()))
  } catch {
    // Session state remains active when storage is unavailable.
  }
}

export function useScenePrefs<U = ScenePrefsState>(
  selector: (state: ScenePrefsState) => U = (s) => s as unknown as U,
  isEqual?: EqualityFn<U>,
): U {
  return useTransientSelector(scenePrefsStore, selector, isEqual)
}

// Mirrors PREFERENCES_STORAGE_KEY in components/StudioPreferencesPanel.tsx (not imported: that module pulls in React UI).
const PREFERENCES_STORAGE_KEY = 'nirmal.studio-preferences.v1'

function storedPreferenceLiteMode(): boolean {
  try {
    const raw = typeof window !== 'undefined' && window.localStorage ? window.localStorage.getItem(PREFERENCES_STORAGE_KEY) : null
    return raw ? (JSON.parse(raw) as { liteMode?: unknown }).liteMode === true : false
  } catch {
    return false
  }
}

/**
 * Single writer for Lite mode DOM state. `data-calm` follows the scene toggle; `data-nirmal-lite`
 * (the selector used by upscale.css, MediaDropzone.css and tokens.css) is on when either the scene
 * toggle or the saved Preferences Lite setting is on, so neither source clobbers the other.
 */
export function applyLiteModeAttributes(lite: boolean): void {
  if (typeof document === 'undefined') return
  const root = document.documentElement
  root.toggleAttribute('data-calm', lite)
  root.setAttribute('data-nirmal-lite', lite || storedPreferenceLiteMode() ? 'on' : 'off')
}

export const scenePrefsActions = {
  setEffect(effect: SceneEffectId, pinnedByUser = true): void {
    if (!isEffectId(effect)) return
    scenePrefsStore.setState({ effect, effectPinnedByUser: pinnedByUser })
    saveScenePrefs()
  },
  syncThemeDefaultEffect(theme: OpticalThemeId): void {
    const state = scenePrefsStore.getState()
    if (!state.effectPinnedByUser) {
      scenePrefsStore.setState({ effect: THEME_DEFAULT_EFFECT[theme] ?? 'crystals' })
    }
  },
  setSpeed(speed: number): void {
    scenePrefsStore.setState({ speed: Math.min(2, Math.max(0.25, Number(speed) || 1)) })
    saveScenePrefs()
  },
  setStrength(strength: number): void {
    scenePrefsStore.setState({ strength: Math.min(2, Math.max(0.25, Number(strength) || 1)) })
    saveScenePrefs()
  },
  setLiteMode(liteMode: boolean): void {
    scenePrefsStore.setState({ liteMode })
    applyLiteModeAttributes(liteMode)
    saveScenePrefs()
  },
  setPanels(patch: Partial<Pick<ScenePrefsState, 'rightDeckOpen' | 'timelineOpen'>>): void {
    scenePrefsStore.setState(patch)
    saveScenePrefs()
  },
}
