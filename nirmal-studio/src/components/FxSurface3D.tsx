import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useState,
  type CSSProperties,
  type HTMLAttributes,
  type MouseEvent,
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

const INTENSITY_MAX_DEG: Record<NonNullable<FxSurface3DProps['intensity']>, number> = {
  subtle: 1.5,
  medium: 2.6,
  hero: 3.8,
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
  const [tilt, setTilt] = useState<{ rx: number; ry: number; gx: number; gy: number } | null>(null)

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

  useEffect(() => {
    if (!motionAllowed) {
      setTilt(null)
    }
  }, [motionAllowed])

  const handleMouseMove = useCallback(
    (event: MouseEvent<HTMLDivElement>) => {
      if (motionAllowed) {
        const rect = event.currentTarget.getBoundingClientRect()
        if (rect.width > 0 && rect.height > 0) {
          const nx = (event.clientX - rect.left) / rect.width
          const ny = (event.clientY - rect.top) / rect.height
          const maxDeg = INTENSITY_MAX_DEG[intensity]
          const rx = Number(((0.5 - ny) * maxDeg).toFixed(2))
          const ry = Number(((nx - 0.5) * maxDeg).toFixed(2))
          setTilt({
            rx,
            ry,
            gx: Math.round(nx * 100),
            gy: Math.round(ny * 100),
          })
        }
      }
      onMouseMove?.(event)
    },
    [intensity, motionAllowed, onMouseMove],
  )

  const handleMouseLeave = useCallback(
    (event: MouseEvent<HTMLDivElement>) => {
      if (tilt !== null) {
        setTilt(null)
      }
      onMouseLeave?.(event)
    },
    [onMouseLeave, tilt],
  )

  // Allow CSS refractive acrylic, elevation shadows, and subtle 3D tilt when motion is allowed;
  // enforce instant zero-motion, zero-blur fallback in Lite / GPU Saver / Reduced / Off modes.
  const fxStyle: CSSProperties | undefined = motionAllowed
    ? tilt
      ? ({
          ...style,
          transform: `perspective(900px) rotateX(${tilt.rx}deg) rotateY(${tilt.ry}deg) translateZ(1px)`,
          '--fx-glow-x': `${tilt.gx}%`,
          '--fx-glow-y': `${tilt.gy}%`,
        } as CSSProperties)
      : style
    : {
        backdropFilter: 'none',
        WebkitBackdropFilter: 'none',
        boxShadow: 'none',
        transform: 'none',
        transition: 'none',
        ...style,
      }

  const classes = [
    'fx-surface-3d',
    `fx-accent-${accent}`,
    `fx-intensity-${intensity}`,
    motionAllowed ? 'fx-motion-active' : 'fx-static',
    tilt ? 'fx-surface-tilting' : '',
    className,
  ]
    .filter(Boolean)
    .join(' ')

  const Tag = as
  return (
    <Tag
      className={classes}
      style={fxStyle}
      data-fx-motion={motionAllowed ? 'active' : 'off'}
      onMouseMove={handleMouseMove}
      onMouseEnter={onMouseEnter}
      onMouseLeave={handleMouseLeave}
      {...rest}
    >
      <div className="fx-surface-content">{children}</div>
    </Tag>
  )
}
