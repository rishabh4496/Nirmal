/**
 * Reusable (i) trigger. Hover or focus opens the guidance, a click pins it open, and Escape or an outside
 * click closes it. The popover is portaled to the body so clipping or blur in the panel it sits in cannot cut
 * it off, and it is placed by `computeInfoTipPlacement` so it stays inside the viewport.
 */
import { useEffect, useId, useLayoutEffect, useRef, useState, type CSSProperties, type MouseEvent } from 'react'
import { createPortal } from 'react-dom'
import { getStudioGuidance, type StudioGuideKey } from '../lib/studioGuidance.ts'
import { computeInfoTipPlacement, INFOTIP_HOVER_CLOSE_MS, type InfoTipPlacement } from './infoTipPlacement.ts'

/** A 14×14 info-in-circle glyph. Drawn inline so no shared icon module has to change. */
export function InfoIcon({ size = 14 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 14 14" aria-hidden="true" focusable="false" className="op-infotip-glyph">
      <circle cx="7" cy="7" r="6" fill="none" stroke="currentColor" strokeWidth="1.3" />
      <circle cx="7" cy="4.1" r="0.95" fill="currentColor" />
      <path d="M7 6.2v4.3" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
    </svg>
  )
}

export interface InfoTipProps {
  /** Key into the studio guidance dictionary. */
  info: StudioGuideKey
  className?: string
}

const sameRect = (a: InfoTipPlacement | null, b: InfoTipPlacement): boolean =>
  a !== null && a.left === b.left && a.top === b.top && a.side === b.side && a.arrowLeft === b.arrowLeft

export function InfoTip({ info, className }: InfoTipProps) {
  const guide = getStudioGuidance(info)
  const popoverId = `${useId()}-info`
  const triggerRef = useRef<HTMLButtonElement>(null)
  const popoverRef = useRef<HTMLDivElement>(null)
  const closeTimer = useRef(0)
  /**
   * Escape hands focus back to the trigger. That focus must not reopen the popover it just closed, or the
   * keyboard user is trapped in a loop of Escape and refocus.
   */
  const suppressFocusOpenRef = useRef(false)
  /** Hover or keyboard focus shows the guidance; a click pins it open until dismissed. */
  const [engaged, setEngaged] = useState(false)
  const [pinned, setPinned] = useState(false)
  const [place, setPlace] = useState<InfoTipPlacement | null>(null)
  const [theme, setTheme] = useState<string | null>(null)
  const open = pinned || engaged

  const cancelClose = () => {
    window.clearTimeout(closeTimer.current)
    closeTimer.current = 0
  }
  // A short delay lets the pointer cross the gap from the trigger onto the popover.
  const scheduleClose = () => {
    cancelClose()
    closeTimer.current = window.setTimeout(() => setEngaged(false), INFOTIP_HOVER_CLOSE_MS)
  }
  const dismiss = (returnFocus: boolean) => {
    cancelClose()
    setPinned(false)
    setEngaged(false)
    if (returnFocus) {
      suppressFocusOpenRef.current = true
      triggerRef.current?.focus()
      // A trigger that already had focus fires no focus event, so clear the flag in case none consumed it.
      suppressFocusOpenRef.current = false
    }
  }

  useEffect(() => () => cancelClose(), [])

  useLayoutEffect(() => {
    if (!open) return undefined
    const update = () => {
      const trigger = triggerRef.current
      const popover = popoverRef.current
      if (!trigger || !popover) return
      const anchor = trigger.getBoundingClientRect()
      const box = popover.getBoundingClientRect()
      const next = computeInfoTipPlacement({
        anchor: { left: anchor.left, top: anchor.top, width: anchor.width, height: anchor.height },
        popover: { width: box.width, height: box.height },
        viewport: { width: window.innerWidth, height: window.innerHeight },
      })
      setPlace((previous) => (sameRect(previous, next) ? previous : next))
      // Modal InfoTips (Preferences, Model Hub) portal outside .op-studio-root, so the studio's theme is the fallback.
      setTheme(
        trigger.closest('[data-optical-theme]')?.getAttribute('data-optical-theme')
        ?? document.querySelector('.op-studio-root')?.getAttribute('data-optical-theme')
        ?? null,
      )
    }
    update()
    window.addEventListener('resize', update)
    window.addEventListener('scroll', update, true)
    return () => {
      window.removeEventListener('resize', update)
      window.removeEventListener('scroll', update, true)
    }
  }, [open, info])

  useEffect(() => {
    if (!open) return undefined
    const onPointerDown = (event: globalThis.PointerEvent) => {
      const target = event.target as Node | null
      if (target && (triggerRef.current?.contains(target) || popoverRef.current?.contains(target))) return
      dismiss(false)
    }
    const onKeyDown = (event: globalThis.KeyboardEvent) => {
      if (event.key !== 'Escape') return
      // Stopped in the capture phase, so an enclosing dialog does not also close on this Escape.
      event.stopPropagation()
      // Focus goes back to the trigger only when it was already in this InfoTip. A hover-opened popover must not
      // pull focus out of the input the user is editing.
      const active = document.activeElement
      const focusInside = active instanceof Node
        && (Boolean(popoverRef.current?.contains(active)) || Boolean(triggerRef.current?.contains(active)))
      dismiss(focusInside)
    }
    document.addEventListener('pointerdown', onPointerDown)
    window.addEventListener('keydown', onKeyDown, true)
    return () => {
      document.removeEventListener('pointerdown', onPointerDown)
      window.removeEventListener('keydown', onKeyDown, true)
    }
    // `dismiss` only reads refs and setters, which are stable for this open session.
  }, [open])

  const onTriggerClick = (event: MouseEvent<HTMLButtonElement>) => {
    // The trigger can sit inside a <summary>, where a click would also toggle the section.
    event.preventDefault()
    event.stopPropagation()
    if (pinned) {
      dismiss(false)
      return
    }
    cancelClose()
    setPinned(true)
    setEngaged(true)
  }

  const popover = open ? createPortal(
    <div
      ref={popoverRef}
      id={popoverId}
      role="dialog"
      aria-label={guide.title}
      tabIndex={-1}
      className="op-infotip-pop"
      data-placement={place?.side ?? 'bottom'}
      data-optical-theme={theme ?? undefined}
      style={place
        ? { left: place.left, top: place.top, '--op-infotip-arrow-x': `${place.arrowLeft}px` } as CSSProperties
        : { left: 0, top: 0, visibility: 'hidden' }}
      onPointerEnter={cancelClose}
      onPointerLeave={() => { if (!pinned) scheduleClose() }}
      /* The portal still bubbles through React to the card it sits beside (ModelCards' 3D tilt), so stop it here. */
      onPointerMove={(event) => event.stopPropagation()}
    >
      {/* The body, not the popover, scrolls, so the arrow outside the box is never clipped. */}
      <div className="op-infotip-body">
        <header className="op-infotip-head">
          <strong className="op-infotip-title">{guide.title}</strong>
          {guide.badge ? <span className="op-infotip-badge">{guide.badge}</span> : null}
        </header>
        <section className="op-infotip-sec">
          <h3>What it does</h3>
          <p>{guide.whatItDoes}</p>
        </section>
        <section className="op-infotip-sec">
          <h3>What it will do to your clip</h3>
          <p>{guide.clipEffect}</p>
        </section>
        <section className="op-infotip-sec">
          <h3>Recommendation</h3>
          <p>{guide.recommendation}</p>
        </section>
        {guide.speedVram ? (
          <p className="op-infotip-chip"><span>Speed &amp; VRAM</span>{guide.speedVram}</p>
        ) : null}
      </div>
    </div>,
    document.body,
  ) : null

  return (
    <>
      <button
        ref={triggerRef}
        type="button"
        className={className ? `op-infotip-trigger ${className}` : 'op-infotip-trigger'}
        aria-label={`Info: ${guide.title}`}
        aria-expanded={open}
        aria-haspopup="dialog"
        aria-controls={open ? popoverId : undefined}
        data-pinned={pinned || undefined}
        onPointerEnter={(event) => {
          if (event.pointerType !== 'mouse') return
          cancelClose()
          setEngaged(true)
        }}
        onPointerLeave={(event) => {
          if (event.pointerType === 'mouse' && !pinned) scheduleClose()
        }}
        onFocus={() => {
          if (suppressFocusOpenRef.current) {
            suppressFocusOpenRef.current = false
            return
          }
          setEngaged(true)
        }}
        onBlur={(event) => {
          const next = event.relatedTarget
          if (next instanceof Node && popoverRef.current?.contains(next)) return
          dismiss(false)
        }}
        onClick={onTriggerClick}
      >
        <InfoIcon />
      </button>
      {popover}
    </>
  )
}
