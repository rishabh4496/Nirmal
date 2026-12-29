import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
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

const MAX_TILT_DEG = {
  subtle: 3.8,
  medium: 7.2,
  hero: 9.5,
} as const

const MAX_PARALLAX_PX = {
  subtle: 8,
  medium: 14,
  hero: 20,
} as const

const REST_TILT = {
  rx: 0,
  ry: 0,
  mx: 50,
  my: 50,
  px: 0,
  py: 0,
  angle: 135,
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
  const ref = useRef<HTMLDivElement | null>(null)
  const rafRef = useRef<number>(0)
  const pendingRef = useRef<typeof REST_TILT | null>(null)
  const [hovered, setHovered] = useState(false)
  const [tilt, setTilt] = useState(REST_TILT)

  const activeFx =
    interactive && hoverFxEnabled && !liteMode && !gpuSaverActive && effectiveMotion === 'full'

  useEffect(() => {
    if (!activeFx) {
      if (rafRef.current) {
        window.cancelAnimationFrame(rafRef.current)
        rafRef.current = 0
      }
      pendingRef.current = null
      setHovered(false)
      setTilt(REST_TILT)
    }
    return () => {
      if (rafRef.current) {
        window.cancelAnimationFrame(rafRef.current)
        rafRef.current = 0
      }
    }
  }, [activeFx])

  const handleMouseMove = useCallback(
    (event: MouseEvent<HTMLDivElement>) => {
      onMouseMove?.(event)
      if (!activeFx || !ref.current) return
      const rect = ref.current.getBoundingClientRect()
      if (rect.width <= 0 || rect.height <= 0) return
      const px = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width))
      const py = Math.min(1, Math.max(0, (event.clientY - rect.top) / rect.height))
      const maxDeg = MAX_TILT_DEG[intensity]
      const maxShift = MAX_PARALLAX_PX[intensity]
      const ry = (px - 0.5) * 2 * maxDeg
      const rx = (0.5 - py) * 2 * maxDeg
      const shiftX = (0.5 - px) * 2 * maxShift
      const shiftY = (0.5 - py) * 2 * maxShift
      const angle = Math.round((Math.atan2(py - 0.5, px - 0.5) * 180) / Math.PI + 90)
      pendingRef.current = {
        rx: Math.round(rx * 100) / 100,
        ry: Math.round(ry * 100) / 100,
        mx: Math.round(px * 1000) / 10,
        my: Math.round(py * 1000) / 10,
        px: Math.round(shiftX * 10) / 10,
        py: Math.round(shiftY * 10) / 10,
        angle,
      }
      if (!rafRef.current) {
        rafRef.current = window.requestAnimationFrame(() => {
          rafRef.current = 0
          if (pendingRef.current) {
            setTilt(pendingRef.current)
          }
        })
      }
    },
    [activeFx, intensity, onMouseMove],
  )

  const handleMouseEnter = useCallback(
    (event: MouseEvent<HTMLDivElement>) => {
      onMouseEnter?.(event)
      if (activeFx) setHovered(true)
    },
    [activeFx, onMouseEnter],
  )

  const handleMouseLeave = useCallback(
    (event: MouseEvent<HTMLDivElement>) => {
      onMouseLeave?.(event)
      if (rafRef.current) {
        window.cancelAnimationFrame(rafRef.current)
        rafRef.current = 0
      }
      pendingRef.current = null
      setHovered(false)
      setTilt(REST_TILT)
    },
    [onMouseLeave],
  )

  const fxStyle: CSSProperties = activeFx
    ? {
        ...style,
        ['--fx-rx' as string]: `${tilt.rx}deg`,
        ['--fx-ry' as string]: `${tilt.ry}deg`,
        ['--fx-mx' as string]: `${tilt.mx}%`,
        ['--fx-my' as string]: `${tilt.my}%`,
        ['--fx-px' as string]: `${tilt.px}px`,
        ['--fx-py' as string]: `${tilt.py}px`,
        ['--fx-angle' as string]: `${tilt.angle}deg`,
      }
    : { ...style }

  const classes = [
    'fx-surface-3d',
    `fx-accent-${accent}`,
    `fx-intensity-${intensity}`,
    activeFx ? 'fx-enabled' : 'fx-static',
    activeFx && hovered ? 'fx-hovered' : '',
    className,
  ]
    .filter(Boolean)
    .join(' ')

  const Tag = as
  return (
    <Tag
      ref={ref as never}
      className={classes}
      style={fxStyle}
      onMouseMove={handleMouseMove}
      onMouseEnter={handleMouseEnter}
      onMouseLeave={handleMouseLeave}
      {...rest}
    >
      {activeFx ? <span className="fx-specular-layer" aria-hidden="true" /> : null}
      {activeFx ? <span className="fx-parallax-highlight" aria-hidden="true" /> : null}
      {activeFx ? <span className="fx-border-glow" aria-hidden="true" /> : null}
      <div className="fx-surface-content">{children}</div>
    </Tag>
  )
}
