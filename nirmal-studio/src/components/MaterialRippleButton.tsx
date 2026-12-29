import { motion } from 'framer-motion'
import {
  forwardRef,
  useCallback,
  useEffect,
  useRef,
  useState,
  type ButtonHTMLAttributes,
  type CSSProperties,
  type MouseEvent,
  type PointerEvent,
  type ReactNode,
} from 'react'
import { useStudioVisualFx } from './FxSurface3D'

export type MaterialButtonVariant = 'tonal' | 'filled' | 'outlined' | 'elevated' | 'pill'
export type MaterialButtonAccent = 'cyan' | 'violet' | 'emerald' | 'amber' | 'magenta'

export interface MaterialRippleButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: MaterialButtonVariant
  accent?: MaterialButtonAccent
  active?: boolean
  magnetic?: boolean
  children: ReactNode
}

interface RippleWave {
  id: number
  x: number
  y: number
  size: number
}

const RIPPLE_DURATION_MS = 620

export const MaterialRippleButton = forwardRef<HTMLButtonElement, MaterialRippleButtonProps>(
  function MaterialRippleButton(
    {
      variant = 'tonal',
      accent = 'cyan',
      active = false,
      magnetic = true,
      disabled = false,
      type = 'button',
      className = '',
      style,
      children,
      onPointerDown,
      onMouseMove,
      onMouseLeave,
      onClick,
      ...rest
    },
    forwardedRef,
  ) {
    const { hoverFxEnabled, liteMode, gpuSaverActive, effectiveMotion } = useStudioVisualFx()
    const innerRef = useRef<HTMLButtonElement | null>(null)
    const nextRippleId = useRef(0)
    const timersRef = useRef<number[]>([])
    const [ripples, setRipples] = useState<RippleWave[]>([])
    const [pointer, setPointer] = useState({ mx: 50, my: 50, magX: 0, magY: 0, hovered: false })

    const fxActive =
      hoverFxEnabled && !liteMode && !gpuSaverActive && effectiveMotion === 'full' && !disabled

    const setRefs = useCallback(
      (node: HTMLButtonElement | null) => {
        innerRef.current = node
        if (typeof forwardedRef === 'function') {
          forwardedRef(node)
        } else if (forwardedRef) {
          forwardedRef.current = node
        }
      },
      [forwardedRef],
    )

    useEffect(() => {
      return () => {
        for (const timerId of timersRef.current) {
          window.clearTimeout(timerId)
        }
        timersRef.current = []
      }
    }, [])

    useEffect(() => {
      if (!fxActive) {
        setRipples([])
        setPointer({ mx: 50, my: 50, magX: 0, magY: 0, hovered: false })
      }
    }, [fxActive])

    const spawnRipple = useCallback(
      (clientX: number, clientY: number) => {
        if (!fxActive || !innerRef.current) return
        const rect = innerRef.current.getBoundingClientRect()
        if (rect.width <= 0 || rect.height <= 0) return
        const x = clientX - rect.left
        const y = clientY - rect.top
        const maxDistX = Math.max(x, rect.width - x)
        const maxDistY = Math.max(y, rect.height - y)
        const size = Math.ceil(Math.hypot(maxDistX, maxDistY) * 2.1)
        const id = ++nextRippleId.current
        setRipples((prev) => [...prev.slice(-4), { id, x, y, size }])
        const timerId = window.setTimeout(() => {
          setRipples((prev) => prev.filter((item) => item.id !== id))
          timersRef.current = timersRef.current.filter((t) => t !== timerId)
        }, RIPPLE_DURATION_MS)
        timersRef.current.push(timerId)
      },
      [fxActive],
    )

    const handlePointerDown = useCallback(
      (event: PointerEvent<HTMLButtonElement>) => {
        onPointerDown?.(event)
        if (!fxActive || event.button !== 0) return
        spawnRipple(event.clientX, event.clientY)
      },
      [fxActive, onPointerDown, spawnRipple],
    )

    const handleMouseMove = useCallback(
      (event: MouseEvent<HTMLButtonElement>) => {
        onMouseMove?.(event)
        if (!fxActive || !innerRef.current) return
        const rect = innerRef.current.getBoundingClientRect()
        if (rect.width <= 0 || rect.height <= 0) return
        const px = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width))
        const py = Math.min(1, Math.max(0, (event.clientY - rect.top) / rect.height))
        const magX = magnetic ? Math.round((px - 0.5) * 6 * 100) / 100 : 0
        const magY = magnetic ? Math.round((py - 0.5) * 4.5 * 100) / 100 : 0
        setPointer({
          mx: Math.round(px * 1000) / 10,
          my: Math.round(py * 1000) / 10,
          magX,
          magY,
          hovered: true,
        })
      },
      [fxActive, magnetic, onMouseMove],
    )

    const handleMouseLeave = useCallback(
      (event: MouseEvent<HTMLButtonElement>) => {
        onMouseLeave?.(event)
        setPointer({ mx: 50, my: 50, magX: 0, magY: 0, hovered: false })
      },
      [onMouseLeave],
    )

    const classes = [
      'm3-ripple-btn',
      `m3-btn-variant-${variant}`,
      `m3-btn-accent-${accent}`,
      active ? 'm3-btn-active' : '',
      fxActive ? 'm3-btn-fx-on' : 'm3-btn-fx-static',
      fxActive && pointer.hovered ? 'm3-btn-hovered' : '',
      className,
    ]
      .filter(Boolean)
      .join(' ')

    if (!fxActive) {
      return (
        <button
          ref={setRefs}
          type={type}
          disabled={disabled}
          className={classes}
          style={style}
          onPointerDown={onPointerDown}
          onMouseMove={onMouseMove}
          onMouseLeave={onMouseLeave}
          onClick={onClick}
          {...rest}
        >
          <span className="m3-btn-content">{children}</span>
        </button>
      )
    }

    const fxStyle: CSSProperties = {
      ...style,
      ['--m3-mx' as string]: `${pointer.mx}%`,
      ['--m3-my' as string]: `${pointer.my}%`,
    }

    const {
      onDrag: _onDrag,
      onDragStart: _onDragStart,
      onDragEnd: _onDragEnd,
      onAnimationStart: _onAnimationStart,
      ...motionSafeRest
    } = rest

    return (
      <motion.button
        ref={setRefs}
        type={type}
        disabled={disabled}
        className={classes}
        style={fxStyle}
        animate={{ x: pointer.magX, y: pointer.hovered ? pointer.magY - 1.5 : 0 }}
        whileTap={{ scale: 0.97 }}
        transition={{ type: 'spring', stiffness: 460, damping: 28, mass: 0.65 }}
        onPointerDown={handlePointerDown}
        onMouseMove={handleMouseMove}
        onMouseLeave={handleMouseLeave}
        onClick={onClick}
        {...motionSafeRest}
      >
        <span className="m3-btn-glow" aria-hidden="true" />
        <span className="m3-btn-ripples" aria-hidden="true">
          {ripples.map((wave) => (
            <span
              key={wave.id}
              className="m3-ripple-wave"
              style={{
                left: `${wave.x}px`,
                top: `${wave.y}px`,
                width: `${wave.size}px`,
                height: `${wave.size}px`,
              }}
            />
          ))}
        </span>
        <span className="m3-btn-content">{children}</span>
      </motion.button>
    )
  },
)
