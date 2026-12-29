import {
  createContext,
  useCallback,
  useContext,
  useRef,
  useState,
  type CSSProperties,
  type HTMLAttributes,
  type MouseEvent,
  type ReactNode,
} from 'react'

export interface StudioVisualFxState {
  hoverFxEnabled: boolean
  liteMode: boolean
  gpuSaverActive: boolean
  effectiveMotion: 'full' | 'reduced' | 'off'
  toggleHoverFx: () => void
  toggleLiteMode: () => void
}

export const DEFAULT_VISUAL_FX_STATE: StudioVisualFxState = {
  hoverFxEnabled: true,
  liteMode: false,
  gpuSaverActive: false,
  effectiveMotion: 'full',
  toggleHoverFx: () => {},
  toggleLiteMode: () => {},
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
  subtle: 3.5,
  medium: 6.5,
  hero: 9,
} as const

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
  const [hovered, setHovered] = useState(false)
  const [tilt, setTilt] = useState({ rx: 0, ry: 0, mx: 50, my: 50, angle: 135 })

  const activeFx = interactive && hoverFxEnabled && !liteMode && !gpuSaverActive && effectiveMotion === 'full'

  const handleMouseMove = useCallback(
    (event: MouseEvent<HTMLDivElement>) => {
      onMouseMove?.(event)
      if (!activeFx || !ref.current) return
      const rect = ref.current.getBoundingClientRect()
      if (rect.width <= 0 || rect.height <= 0) return
      const px = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width))
      const py = Math.min(1, Math.max(0, (event.clientY - rect.top) / rect.height))
      const maxDeg = MAX_TILT_DEG[intensity]
      const ry = (px - 0.5) * 2 * maxDeg
      const rx = (0.5 - py) * 2 * maxDeg
      const angle = Math.round((Math.atan2(py - 0.5, px - 0.5) * 180) / Math.PI + 90)
      setTilt({
        rx: Math.round(rx * 100) / 100,
        ry: Math.round(ry * 100) / 100,
        mx: Math.round(px * 1000) / 10,
        my: Math.round(py * 1000) / 10,
        angle,
      })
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
      setHovered(false)
      setTilt({ rx: 0, ry: 0, mx: 50, my: 50, angle: 135 })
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
      {activeFx ? <span className="fx-border-glow" aria-hidden="true" /> : null}
      <div className="fx-surface-content">{children}</div>
    </Tag>
  )
}
