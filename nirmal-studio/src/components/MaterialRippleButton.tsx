import {
  forwardRef,
  useEffect,
  useState,
  type ButtonHTMLAttributes,
  type CSSProperties,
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

export const MaterialRippleButton = forwardRef<HTMLButtonElement, MaterialRippleButtonProps>(
  function MaterialRippleButton(
    {
      variant = 'tonal',
      accent = 'cyan',
      active = false,
      magnetic: _magnetic = true,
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

    const transitionsAllowed =
      hoverFxEnabled &&
      !liteMode &&
      !gpuSaverActive &&
      effectiveMotion === 'full' &&
      !envBlocked &&
      !disabled

    const classes = [
      'm3-ripple-btn',
      `m3-btn-variant-${variant}`,
      `m3-btn-accent-${accent}`,
      active ? 'm3-btn-active' : '',
      'm3-btn-fx-static',
      'focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--nrm-accent,#79BFFF)]',
      className,
    ]
      .filter(Boolean)
      .join(' ')

    // Crisp flat Pro Reference Monitor button: 100ms surface transition, accessible focus ring,
    // zero neon glow rim, zero magnetic offset, and zero ripple/motion overhead.
    const flatStyle: CSSProperties = {
      boxShadow: 'none',
      transform: 'none',
      transition: transitionsAllowed
        ? 'background-color 100ms ease-out, border-color 100ms ease-out, color 100ms ease-out'
        : 'none',
      ...style,
    }

    return (
      <button
        ref={forwardedRef}
        type={type}
        disabled={disabled}
        className={classes}
        style={flatStyle}
        onPointerDown={onPointerDown}
        onMouseMove={onMouseMove}
        onMouseLeave={onMouseLeave}
        onClick={onClick}
        {...rest}
      >
        <span className="m3-btn-content">{children}</span>
      </button>
    )
  },
)
