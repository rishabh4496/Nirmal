import {
  createContext,
  useContext,
  useEffect,
  useState,
  type CSSProperties,
  type HTMLAttributes,
  type ReactNode,
} from 'react'

export type StudioFxTheme = 'mineral' | 'slate' | 'paper' | 'high-contrast'

export interface StudioVisualFxState {
  hoverFxEnabled: boolean
  liteMode: boolean
  gpuSaverActive: boolean
  effectiveMotion: 'full' | 'reduced' | 'off'
  theme?: StudioFxTheme
  toggleHoverFx: () => void
  toggleLiteMode: () => void
  toggleTheme?: () => void
}

export const DEFAULT_VISUAL_FX_STATE: StudioVisualFxState = {
  hoverFxEnabled: true,
  liteMode: false,
  gpuSaverActive: false,
  effectiveMotion: 'full',
  theme: 'mineral',
  toggleHoverFx: () => {},
  toggleLiteMode: () => {},
  toggleTheme: () => {},
}

export const StudioVisualFxContext = createContext<StudioVisualFxState>(DEFAULT_VISUAL_FX_STATE)

export function useStudioVisualFx(): StudioVisualFxState {
  return useContext(StudioVisualFxContext)
}

export interface FxSurface3DProps extends HTMLAttributes<HTMLDivElement> {
  children: ReactNode
  accent?: 'cyan' | 'violet' | 'emerald' | 'amber' | 'magenta'
  intensity?: 'subtle' | 'medium' | 'hero'
  interactive?: boolean
  as?: 'div' | 'section' | 'article'
}

function readEnvironmentMotionBlocked(): boolean {
  if (typeof window === 'undefined' || typeof document === 'undefined') return false
  const prefersReduced =
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches
  const root = document.documentElement
  const motion = root.getAttribute('data-nirmal-motion')
  return (
    prefersReduced ||
    motion === 'reduced' ||
    motion === 'off' ||
    root.getAttribute('data-nirmal-lite') === 'on' ||
    root.getAttribute('data-nirmal-gpu-saver') === 'active'
  )
}

export function FxSurface3D({
  children,
  accent = 'cyan',
  intensity = 'medium',
  interactive = true,
  className = '',
  style,
  as = 'div',
  onMouseMove,
  onMouseEnter,
  onMouseLeave,
  ...rest
}: FxSurface3DProps) {
  const { hoverFxEnabled, liteMode, gpuSaverActive, effectiveMotion } = useStudioVisualFx()
  const [envBlocked, setEnvBlocked] = useState(false)

  useEffect(() => {
    const sync = () => setEnvBlocked(readEnvironmentMotionBlocked())
    sync()

    const mediaQuery =
      typeof window !== 'undefined' && typeof window.matchMedia === 'function'
        ? window.matchMedia('(prefers-reduced-motion: reduce)')
        : null
    mediaQuery?.addEventListener('change', sync)

    let observer: MutationObserver | null = null
    if (typeof MutationObserver !== 'undefined' && typeof document !== 'undefined') {
      observer = new MutationObserver(sync)
      observer.observe(document.documentElement, {
        attributes: true,
        attributeFilter: ['data-nirmal-motion', 'data-nirmal-lite', 'data-nirmal-gpu-saver'],
      })
    }

    return () => {
      mediaQuery?.removeEventListener('change', sync)
      observer?.disconnect()
    }
  }, [])

  const motionAllowed =
    interactive &&
    hoverFxEnabled &&
    !liteMode &&
    !gpuSaverActive &&
    effectiveMotion === 'full' &&
    !envBlocked

  // Pro Reference Monitor flat hierarchy: rock-steady panels with 1px borders,
  // zero 3D tilt, zero neon border sheen, zero spotlight, and zero blur overhead.
  const fxStyle: CSSProperties = {
    backdropFilter: 'none',
    WebkitBackdropFilter: 'none',
    boxShadow: 'none',
    transform: 'none',
    transition: motionAllowed ? 'border-color 100ms ease-out' : 'none',
    ...style,
  }

  const classes = [
    'fx-surface-3d',
    `fx-accent-${accent}`,
    `fx-intensity-${intensity}`,
    'fx-static',
    className,
  ]
    .filter(Boolean)
    .join(' ')

  const Tag = as
  return (
    <Tag
      className={classes}
      style={fxStyle}
      data-fx-motion={motionAllowed ? 'subtle' : 'off'}
      onMouseMove={onMouseMove}
      onMouseEnter={onMouseEnter}
      onMouseLeave={onMouseLeave}
      {...rest}
    >
      <div className="fx-surface-content">{children}</div>
    </Tag>
  )
}
