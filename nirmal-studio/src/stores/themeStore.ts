// Stage 3 base stub — owned exclusively by SA-04-CLAUDE2B
import { useSyncExternalStore } from 'react'
import { DEFAULT_OPTICAL_THEME } from '../scene/themes'
import type { ThemeWorkspaceState } from '../contracts/opticalStudioContract'
import { createTransientStore } from './stageStore'

export const INITIAL_THEME_STATE: ThemeWorkspaceState = {
  theme: DEFAULT_OPTICAL_THEME,
  leftBinOpen: true,
  leftBinWidthPx: 256,
  rightDeckWidthPx: 344,
  bottomDrawerHeightPx: 240,
  modelHubOpen: false,
  preferencesOpen: false,
}

export const themeStore = createTransientStore<ThemeWorkspaceState>(INITIAL_THEME_STATE)

export function useThemeStore<U = ThemeWorkspaceState>(
  selector: (state: ThemeWorkspaceState) => U = (s) => s as unknown as U,
): U {
  return useSyncExternalStore(
    (cb) => themeStore.subscribe(cb),
    () => selector(themeStore.getState()),
    () => selector(INITIAL_THEME_STATE),
  )
}
