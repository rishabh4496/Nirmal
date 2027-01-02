import { useEffect, useRef, useState, type ReactNode } from 'react'
import { trapTabKey } from '../drawers/PreferencesModal'
import { flushSync } from 'react-dom'
import {
  IconBolt,
  IconLayers,
  IconMoon,
  IconSliders,
  IconSpark,
  IconSun,
} from '../components/StudioIcons.tsx'
import {
  SCENE_EFFECTS,
  STUDIO_LAYOUT_PRESETS,
  scenePrefsActions,
  useScenePrefs,
  type SceneEffectId,
} from '../scene/scenePrefsStore.ts'
import { OPTICAL_THEMES, type OpticalThemeId } from '../scene/themes.ts'
import { themeStore, useThemeStore } from '../stores/themeStore.ts'
import { InfoTip } from '../components/InfoTip.tsx'
import type { StudioGuideKey } from '../lib/studioGuidance.ts'

/** Radial View-Transition reveal spreading outward from the clicked theme card (ReCast pattern). */
export function pickOpticalThemeWithReveal(id: OpticalThemeId, from?: Element | null): void {
  const apply = () => {
    flushSync(() => {
      themeStore.setState({ theme: id })
    })
  }
  const lite = typeof document !== 'undefined' && document.documentElement.hasAttribute('data-calm')
  const reduced = typeof window !== 'undefined'
    && typeof window.matchMedia === 'function'
    && window.matchMedia('(prefers-reduced-motion: reduce)').matches
  const docWithVt = typeof document !== 'undefined'
    ? (document as Document & { startViewTransition?: (cb: () => void) => { ready: Promise<void> } })
    : null
  if (lite || reduced || !docWithVt?.startViewTransition || !from) {
    apply()
    return
  }
  const box = from.getBoundingClientRect()
  const x = box.left + box.width / 2
  const y = box.top + box.height / 2
  const radius = Math.hypot(Math.max(x, window.innerWidth - x), Math.max(y, window.innerHeight - y))
  try {
    docWithVt.startViewTransition(apply).ready.then(() => {
      document.documentElement.animate(
        { clipPath: [`circle(0px at ${x}px ${y}px)`, `circle(${radius}px at ${x}px ${y}px)`] },
        { duration: 560, easing: 'cubic-bezier(0.22, 1, 0.36, 1)', pseudoElement: '::view-transition-new(root)' },
      )
    }).catch(() => undefined)
  } catch {
    apply()
  }
}

interface PopoverMenuProps {
  icon: ReactNode
  label: string
  hint: string
  wide?: boolean
  /** Guidance shown by an (i) at the top of the panel. */
  info?: StudioGuideKey
  children: (close: () => void) => ReactNode
}

export function PopoverMenu({ icon, label, hint, wide = false, info, children }: PopoverMenuProps) {
  const [open, setOpen] = useState(false)
  const rootRef = useRef<HTMLDivElement>(null)
  const buttonRef = useRef<HTMLButtonElement>(null)

  useEffect(() => {
    if (!open) return
    const onPointerDown = (event: PointerEvent) => {
      if (rootRef.current?.contains(event.target as Node)) return
      // A pinned InfoTip portals to <body>, so it is outside this menu; interacting with it must not close the menu.
      if ((event.target as Element | null)?.closest?.('.op-infotip-pop')) return
      setOpen(false)
    }
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Tab') {
        // Tab cycles through the trigger and the open panel instead of leaking focus into the page behind.
        trapTabKey(event, rootRef.current)
        return
      }
      if (event.key !== 'Escape') return
      // On document, ahead of LiveTerminalDrawer's window listener: the menu closes and the drawer underneath stays open.
      event.preventDefault()
      setOpen(false)
      buttonRef.current?.focus()
    }
    window.addEventListener('pointerdown', onPointerDown)
    document.addEventListener('keydown', onKeyDown)
    return () => {
      window.removeEventListener('pointerdown', onPointerDown)
      document.removeEventListener('keydown', onKeyDown)
    }
  }, [open])

  return (
    <div className="op-menu" ref={rootRef}>
      <button
        ref={buttonRef}
        type="button"
        className="op-topbar-button op-menu-trigger"
        aria-expanded={open}
        aria-haspopup="true"
        title={hint}
        onClick={() => setOpen((v) => !v)}
      >
        {icon}
        <span className="op-menu-label">{label}</span>
      </button>
      {open && (
        <div className={`op-menu-panel${wide ? ' op-menu-wide' : ''}`}>
          {info ? <div className="op-info-row"><InfoTip info={info} /></div> : null}
          {children(() => {
            setOpen(false)
            buttonRef.current?.focus()
          })}
        </div>
      )}
    </div>
  )
}

export function LayoutPopoverMenu() {
  const leftBinOpen = useThemeStore((s) => s.leftBinOpen)
  const rightDeckOpen = useScenePrefs((s) => s.rightDeckOpen)
  const timelineOpen = useScenePrefs((s) => s.timelineOpen)

  return (
    <PopoverMenu icon={<IconLayers size={15} />} label="Layout" hint="Arrange workspace panels" info="layout.menu">
      {(close) => (
        <>
          <div className="op-menu-cards op-menu-cards-2" role="group" aria-label="Workspace arrangements">
            {STUDIO_LAYOUT_PRESETS.map((preset) => (
              <div key={preset.id} className="op-card-cell">
              <button
                type="button"
                className="op-deal-card"
                onClick={() => {
                  themeStore.setState({
                    leftBinOpen: preset.leftOpen,
                    leftBinWidthPx: preset.leftWidth,
                    rightDeckWidthPx: preset.rightWidth,
                  })
                  scenePrefsActions.setPanels({
                    rightDeckOpen: preset.rightOpen,
                    timelineOpen: preset.timelineOpen,
                  })
                  close()
                }}
              >
                <strong>{preset.name}</strong>
                <small>{preset.hint}</small>
              </button>
              <InfoTip info={`layout.${preset.id}` as StudioGuideKey} className="op-card-info" />
              </div>
            ))}
          </div>
          <div className="op-menu-controls">
            <div className="op-info-host">
              <label className="op-switch-row">
                <span>Media Bin shelf</span>
                <input
                  type="checkbox"
                  className="op-switch"
                  checked={leftBinOpen}
                  onChange={(e) => themeStore.setState({ leftBinOpen: e.currentTarget.checked })}
                />
              </label>
              <InfoTip info="panel.bin" />
            </div>
            <div className="op-info-host">
              <label className="op-switch-row">
                <span>Specialist Deck inspector</span>
                <input
                  type="checkbox"
                  className="op-switch"
                  checked={rightDeckOpen}
                  onChange={(e) => scenePrefsActions.setPanels({ rightDeckOpen: e.currentTarget.checked })}
                />
              </label>
              <InfoTip info="panel.deck" />
            </div>
            <div className="op-info-host">
              <label className="op-switch-row">
                <span>Timeline &amp; span strip</span>
                <input
                  type="checkbox"
                  className="op-switch"
                  checked={timelineOpen}
                  onChange={(e) => scenePrefsActions.setPanels({ timelineOpen: e.currentTarget.checked })}
                />
              </label>
              <InfoTip info="panel.timeline" />
            </div>
            <p className="op-menu-hint">Drag the floating bars between panels to resize, or double-click a bar to reset.</p>
          </div>
        </>
      )}
    </PopoverMenu>
  )
}

export function SceneEffectsPopoverMenu() {
  const theme = useThemeStore((s) => s.theme)
  const effect = useScenePrefs((s) => s.effect)
  const speed = useScenePrefs((s) => s.speed)
  const strength = useScenePrefs((s) => s.strength)
  const liteMode = useScenePrefs((s) => s.liteMode)
  const activeMeta = SCENE_EFFECTS.find((e) => e.id === effect) ?? SCENE_EFFECTS[0]!

  const pickEffect = (id: SceneEffectId) => {
    scenePrefsActions.setEffect(id, true)
    if (liteMode) scenePrefsActions.setLiteMode(false)
    // Reference Obsidian is a static 0-RAF darkroom; upgrade to Prism Caustics when user explicitly picks live 3D motion.
    if (theme === 'reference-obsidian') {
      themeStore.setState({ theme: 'prism-caustics' })
    }
  }

  return (
    <PopoverMenu icon={<IconSpark size={15} />} label="Scene" hint={`3D WebGL background: ${activeMeta.name}`} wide info="scene.effects">
      {() => (
        <>
          <div className="op-menu-cards" role="radiogroup" aria-label="3D background animation">
            {SCENE_EFFECTS.map((item) => (
              <button
                key={item.id}
                type="button"
                role="radio"
                aria-checked={effect === item.id && !liteMode && theme !== 'reference-obsidian'}
                className="op-deal-card"
                onClick={() => pickEffect(item.id)}
              >
                <span className="op-deal-badge">{item.badge}</span>
                <strong>{item.name}</strong>
                <small>{item.mood}</small>
              </button>
            ))}
          </div>
          <div className="op-menu-controls">
            <div className="op-menu-slider">
              <div className="op-menu-slider-top">
                <span><IconBolt size={13} /> Motion speed</span>
                <output className="op-tabular">{speed.toFixed(2).replace(/\.?0+$/, '')}×</output>
                <InfoTip info="scene.motion" />
              </div>
              <input
                type="range"
                min={0.25}
                max={2}
                step={0.05}
                value={speed}
                disabled={liteMode}
                style={{ '--fill': `${((speed - 0.25) / 1.75) * 100}%` } as React.CSSProperties}
                onChange={(e) => scenePrefsActions.setSpeed(Number(e.currentTarget.value))}
              />
            </div>
            <div className="op-menu-slider">
              <div className="op-menu-slider-top">
                <span><IconSliders size={13} /> Prism intensity</span>
                <output className="op-tabular">{strength.toFixed(2).replace(/\.?0+$/, '')}×</output>
                <InfoTip info="scene.intensity" />
              </div>
              <input
                type="range"
                min={0.25}
                max={2}
                step={0.05}
                value={strength}
                disabled={liteMode}
                style={{ '--fill': `${((strength - 0.25) / 1.75) * 100}%` } as React.CSSProperties}
                onChange={(e) => scenePrefsActions.setStrength(Number(e.currentTarget.value))}
              />
            </div>
            <div className="op-info-host">
              <label className="op-switch-row">
                <span>Lite mode (turn 3D scene &amp; glass blur off)</span>
                <input
                  type="checkbox"
                  className="op-switch"
                  checked={liteMode}
                  onChange={(e) => scenePrefsActions.setLiteMode(e.currentTarget.checked)}
                />
              </label>
              <InfoTip info="scene.lite" />
            </div>
          </div>
        </>
      )}
    </PopoverMenu>
  )
}

export function ThemeCardsPopoverMenu() {
  const theme = useThemeStore((s) => s.theme)
  const current = OPTICAL_THEMES.find((item) => item.id === theme) ?? OPTICAL_THEMES[0]!
  const icon = current.colorScheme === 'light' ? <IconSun size={15} /> : <IconMoon size={15} />

  return (
    <PopoverMenu icon={icon} label="Theme" hint={`Optical Prism theme: ${current.label}`} wide info="theme.menu">
      {(close) => (
        <div className="op-menu-cards" role="radiogroup" aria-label="Optical Prism theme cards">
          {OPTICAL_THEMES.map((item) => (
            <div key={item.id} className="op-card-cell">
            <button
              type="button"
              role="radio"
              aria-checked={item.id === theme}
              className="op-deal-card op-theme-swatch-card"
              data-swatch-scheme={item.colorScheme}
              style={{
                background: `linear-gradient(155deg, ${item.surfaceAlt}, ${item.surfaceBg})`,
                color: item.colorScheme === 'light' ? '#0b1220' : '#f1f4f9',
              }}
              onClick={(event) => {
                pickOpticalThemeWithReveal(item.id, event.currentTarget)
                close()
              }}
            >
              <span className="op-swatch-dots" aria-hidden="true">
                {item.palette.slice(0, 4).map((hex, idx) => (
                  <i key={`${item.id}-${idx}`} style={{ backgroundColor: hex }} />
                ))}
              </span>
              <strong>{item.label}</strong>
              <small style={{ color: item.colorScheme === 'light' ? '#3d4a5c' : '#9aa6b8' }}>
                {item.animated ? 'Living 3D glass' : '0%-GPU neutral grading'}
              </small>
            </button>
            <InfoTip info={`theme.${item.id}` as StudioGuideKey} className="op-card-info" />
            </div>
          ))}
        </div>
      )}
    </PopoverMenu>
  )
}
