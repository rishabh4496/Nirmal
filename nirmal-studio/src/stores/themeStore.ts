import { DEFAULT_OPTICAL_THEME, isOpticalThemeId, type OpticalThemeId } from '../scene/themes.ts'
import type { ThemeWorkspaceState } from '../contracts/opticalStudioContract.ts'
import { createTransientStore, useTransientSelector, type EqualityFn } from './stageStore.ts'

export const THEME_STORAGE_KEY = 'nirmal.theme-workspace.v1'

export const INITIAL_THEME_STATE: ThemeWorkspaceState = {
  theme: DEFAULT_OPTICAL_THEME,
  leftBinOpen: true,
  leftBinWidthPx: 256,
  rightDeckWidthPx: 344,
  bottomDrawerHeightPx: 240,
  modelHubOpen: false,
  preferencesOpen: false,
  terminalOpen: false,
}

export const PANEL_LIMITS = {
  leftBinWidthPx: [180, 480],
  rightDeckWidthPx: [280, 560],
  bottomDrawerHeightPx: [160, 560],
} as const

type PanelKey = keyof typeof PANEL_LIMITS
type ThemeStorage = Pick<Storage, 'getItem' | 'setItem'>

function browserStorage(): ThemeStorage | null {
  try {
    return typeof window === 'undefined' ? null : window.localStorage ?? null
  } catch {
    return null
  }
}

function clampPanel(key: PanelKey, value: number): number {
  const [min, max] = PANEL_LIMITS[key]
  return Number.isFinite(value) ? Math.min(max, Math.max(min, Math.round(value))) : INITIAL_THEME_STATE[key]
}

/** Reads persisted layout preferences, ignoring anything malformed. Overlays never persist. */
export function loadThemeWorkspace(storage: ThemeStorage | null = browserStorage()): ThemeWorkspaceState {
  try {
    const raw = storage?.getItem(THEME_STORAGE_KEY)
    if (!raw) return { ...INITIAL_THEME_STATE }
    const saved = JSON.parse(raw) as Partial<ThemeWorkspaceState>
    const width = (key: PanelKey) => clampPanel(key, Number(saved[key] ?? INITIAL_THEME_STATE[key]))
    return {
      ...INITIAL_THEME_STATE,
      theme: isOpticalThemeId(saved.theme) ? saved.theme : INITIAL_THEME_STATE.theme,
      leftBinOpen: typeof saved.leftBinOpen === 'boolean' ? saved.leftBinOpen : INITIAL_THEME_STATE.leftBinOpen,
      leftBinWidthPx: width('leftBinWidthPx'),
      rightDeckWidthPx: width('rightDeckWidthPx'),
      bottomDrawerHeightPx: width('bottomDrawerHeightPx'),
    }
  } catch {
    return { ...INITIAL_THEME_STATE }
  }
}

export const themeStore = createTransientStore<ThemeWorkspaceState>(loadThemeWorkspace())

export function useThemeStore<U = ThemeWorkspaceState>(
  selector: (state: ThemeWorkspaceState) => U = (s) => s as unknown as U,
  isEqual?: EqualityFn<U>,
): U {
  return useTransientSelector(themeStore, selector, isEqual)
}

export function saveThemeWorkspace(storage: ThemeStorage | null = browserStorage()): void {
  const { theme, leftBinOpen, leftBinWidthPx, rightDeckWidthPx, bottomDrawerHeightPx } = themeStore.getState()
  try {
    storage?.setItem(THEME_STORAGE_KEY, JSON.stringify({
      theme, leftBinOpen, leftBinWidthPx, rightDeckWidthPx, bottomDrawerHeightPx,
    }))
  } catch {
    // Preferences still apply for this session when storage is full or blocked.
  }
}

function persist(patch: Partial<ThemeWorkspaceState>): void {
  themeStore.setState(patch)
  saveThemeWorkspace()
}

export const themeActions = {
  setTheme(theme: OpticalThemeId): void {
    if (isOpticalThemeId(theme)) persist({ theme })
  },
  setLeftBinOpen(leftBinOpen: boolean): void {
    persist({ leftBinOpen })
  },
  toggleLeftBin(): void {
    persist({ leftBinOpen: !themeStore.getState().leftBinOpen })
  },
  /**
   * Live splitter drags should pass `{ commit: false }` and write CSS variables per frame,
   * then commit once on pointer-up so storage is not written at pointer rate.
   */
  setPanelSize(key: PanelKey, px: number, options: { commit?: boolean } = {}): void {
    themeStore.setState({ [key]: clampPanel(key, px) } as Partial<ThemeWorkspaceState>)
    if (options.commit !== false) saveThemeWorkspace()
  },
  setModelHubOpen(modelHubOpen: boolean): void {
    themeStore.setState({ modelHubOpen })
  },
  setPreferencesOpen(preferencesOpen: boolean): void {
    themeStore.setState({ preferencesOpen })
  },
  /** Session-only overlay state: it is not part of the saved workspace, so it never calls `persist`. */
  setTerminalOpen(terminalOpen: boolean): void {
    themeStore.setState({ terminalOpen })
  },
  /**
   * Restores layout defaults. Open overlays (Model Hub, Preferences, Terminal) stay as they are:
   * closing them is not a layout choice.
   */
  reset(): void {
    const { modelHubOpen, preferencesOpen, terminalOpen } = themeStore.getState()
    persist({ ...INITIAL_THEME_STATE, modelHubOpen, preferencesOpen, terminalOpen })
  },
}
